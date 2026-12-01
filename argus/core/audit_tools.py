"""One session-local, evidence-recording tool surface for all comparison arms.

Reuses the production Argus components without hidden LLM calls. Candidate
dependencies are measurements, not protocol-relative verdicts or ground truth.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid
from typing import Any

import pandas as pd

from .agent import AgentContext
from .tool import Tool, ToolRegistry
from .provenance import safe_configuration
from ..agents.schema_agent import SchemaAgent
from ..agents.entity_agent import EntityAgent
from ..agents.leakage_agent import ParallelLeakageScanner
from ..agents.risk_agent import RiskAgent
from ..agents.repair_agent import RepairAgent
from ..agents.evidence_agent import rebuild_confirmed_graph
from ..models.schema import TaskSchema, FieldRole
from ..models.policy import AuditPolicy
from ..tools.sequence import SequenceAligner
from ..tools.literature import SourceOverlapDetector
from ..tools.reaction import SubstrateNormalizer, ReactionSimilarity


def jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value,dict):
        return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [jsonable(v) for v in value]
    return json.loads(json.dumps(value, default=str, ensure_ascii=False))


class AuditToolSession:
    """Per-trial state and allowlisted source files; no shared caches across arms."""

    def __init__(self, dataset_path: str, artifacts: dict[str, str] | None = None,
                 config: dict | None = None, benchmark_name: str = ""):
        self.original_path = Path(dataset_path).resolve(strict=True)
        self.artifacts = {k: Path(v).resolve(strict=True) for k, v in (artifacts or {}).items()}
        self.config = safe_configuration(deepcopy(config or {}))
        # Credentials/model settings must never enter tool observations or prompts.
        self.config.pop("llm", None)
        self.policy = AuditPolicy.model_validate(self.config["audit_policy"]) if self.config.get("audit_policy") else None
        self.policy_verification = None
        self.verification_enabled = True
        self.ctx = AgentContext(dataset_path=str(self.original_path), config=self.config,
                                metadata={"benchmark_name": benchmark_name or self.original_path.stem})
        self._temp = tempfile.TemporaryDirectory(prefix="argus-audit-")
        self.evidence: list[dict] = []
        self.findings = []
        self.reviewed = False
        self.registry = ToolRegistry()
        self._register()

    def close(self):
        self._temp.cleanup()

    def _register(self):
        specs = [
            ("get_tool_contract", "Read exact parameter constraints and reconstruction schema without guessing. Read-only; no scientific verdict.", self.get_tool_contract,
             {"tool_name":"string"}),
            ("retrieve_evidence", "Retrieve an exact character page of a previously observed tool JSON; page text is pinned verbatim into the next request; escaped page payload is capped at 8000 UTF-8 bytes. Continue at next_character; pagination is not a new scientific measurement.", self.retrieve_evidence,
             {"evidence_id":"string", "start_character":"integer=0", "max_characters":"integer=2000 (1..6000)"}),
            ("search_artifacts", "Locate literal case-insensitive keywords in allowlisted materials before reading relevant line ranges. No matches does not prove evidence absent.", self.search_artifacts,
             {"queries":"string[] (1..10 literal keywords)","artifact_ids":"string[] or null=all", "max_matches":"integer=12 (1..30)"}),
            ("read_artifact", "Read allowlisted protocol, code, reference or PDF text with line numbers.", self.read_artifact,
             {"artifact_id":"string", "start_line":"integer=1", "max_lines":"integer=80"}),
            ("profile_dataset", "Inspect original or reconstructed CSV columns, missingness, row counts and split values.", self.profile_dataset, {"view":"raw|working=working"}),
            ("inspect_records", "Inspect zero-based CSV row indices; original row order is preserved.", self.inspect_records,
             {"row_indices":"integer[]", "columns":"string[] or null", "view":"raw|working=working"}),
            ("reconstruct", "Run SchemaAgent/EntityAgent. Original-column -> new-column mapping. Use schema=null for induction; get_tool_contract provides exact TaskSchema. Never fabricate membership. Invalidates downstream state.", self.reconstruct,
             {"column_mapping":"object original_column:new_column={}; recommended sequence/split/substrate_smiles", "schema":"TaskSchema object or null; names AFTER column mapping", "split_values":"object observed_label:train|val|test={}; omit if canonical or missing", "mapping_evidence_ids":"successful evidence IDs for nonidentity split remapping"}),
            ("compare_sequences", "Run existing SequenceAligner on two observed row sequences.", self.compare_sequences,
             {"row_a":"integer", "row_b":"integer", "column":"string=sequence"}),
            ("compare_sources", "Normalize source identifiers with SourceOverlapDetector; do not resolve unpublished aliases.", self.compare_sources,
             {"values":"string[]"}),
            ("normalize_substrates", "Use existing SubstrateNormalizer; reports normalization method.", self.normalize_substrates,
             {"values":"string[]"}),
            ("compare_reactions", "Use existing ReactionSimilarity; fallback methods are explicitly reported.", self.compare_reactions,
             {"reaction_a":"string", "reaction_b":"string"}),
            ("scan_dependencies", "Run the three existing dependency detectors. Returns candidates and completion errors, not a leakage verdict.", self.scan_dependencies, {}),
            ("verify_audit_policy", "Independently recompute the caller-specified operational audit policy on original CSV values. No inferred policy or free-text semantic entailment.", self.verify_audit_policy, {}),
            ("assess_findings", "Apply evidence-cited protocol-relative verdicts to candidate IDs and refresh risk/graph. Undecided candidates stay uncertain.", self.assess_findings,
             {"decisions":"[{finding_id,verdict,reasoning,evidence_ids}]"}),
            ("propose_repairs", "Run existing RepairAgent; expose per-row assignments. Residual counts cover grouping constraints only, not independent full re-audit.", self.propose_repairs,
             {"strategies":"array of sequence-cluster|enzyme-family|paper-level|campaign-level|assay-aware"}),
        ]
        for name, description, function, parameters in specs:
            self.registry.register(Tool(name, description, function, parameters, is_async=True))

    @property
    def catalog(self):
        return [{"name":t.name,"description":t.description,"parameters":t.parameters} for t in self.registry.list()]

    @property
    def inventory(self):
        return {"dataset": self.original_path.name, "artifacts":list(self.artifacts),
                "audit_policy":self.policy.model_dump(mode="json") if self.policy else None,
                "tools":self.catalog, "record_indexing":"zero-based original CSV row positions"}

    @property
    def source_hashes(self):
        return {"dataset":hashlib.sha256(self.original_path.read_bytes()).hexdigest(),
                **{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in self.artifacts.items()}}

    @property
    def implementation_hashes(self):
        root = Path(__file__).resolve().parents[1]
        return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(root.rglob("*.py")) if not p.is_symlink()}

    async def invoke(self, name: str, arguments: dict) -> dict:
        eid = f"E{len(self.evidence)+1:04d}"
        try:
            result = jsonable(await self.registry.invoke(name, **arguments))
            status = "ok"
        except Exception as exc:
            # Tool failures remain explicit and count as tool use in every arm.
            result = {"error_type":type(exc).__name__, "message":str(exc)}
            status = "error"
        observation = {"evidence_id":eid,"tool":name,"arguments":arguments,"status":status,"result":result}
        self.evidence.append(observation)
        return observation

    def _frame(self,view="working"):
        if view not in {"raw","working"}:
            raise ValueError("view must be raw or working")
        return pd.read_csv(self.original_path if view=="raw" else self.ctx.dataset_path)

    def _require_reconstruction(self):
        if self.ctx.task_schema is None or self.ctx.entity_registry is None:
            raise ValueError('Run reconstruct before dependency analysis. Read get_tool_contract(tool_name="reconstruct"); if membership is genuinely missing, defer without fabricating a split.')

    async def get_tool_contract(self, tool_name: str):
        matches=[t for t in self.catalog if t['name']==tool_name]
        if not matches:raise ValueError('Unknown tool; choose a name from the public tool catalog')
        result={'tool':matches[0]}
        if tool_name=='reconstruct':
            result.update(column_mapping_direction='original column -> new column; all values and row order preserved',
                          canonical_columns=['sequence','split','substrate_smiles','organism','ec_number'],
                          schema_names='AFTER column mapping; schema=null uses local induction',
                          task_schema_json_schema=TaskSchema.model_json_schema(),
                          split_values_direction='observed label string -> train|val|test; no arrays; no unobserved labels',
                          missing_membership='Omit split_values. Do not infer membership from row order or invent splits.',
                          identity_labels='Already train/val/test needs no conversion; identity mapping changes no semantics.',
                          evidence_requirement='Every nonidentity split remapping requires successful observed source evidence IDs; this validates provenance existence, not semantic entailment.',
                          provenance='release_file/release_row and their renamed aliases are metadata, not experimental publications',
                          enzyme_identity='EC numbers denote enzyme classes, not unique sequences/proteins')
        return result

    def valid_evidence(self, ids):
        available = {x["evidence_id"] for x in self.evidence if x["status"]=="ok"}
        return isinstance(ids,list) and bool(ids) and all(isinstance(i,str) and i in available for i in ids)

    async def retrieve_evidence(self, evidence_id: str, start_character: int = 0, max_characters: int = 2000):
        from .context_policy import encode
        matches=[e for e in self.evidence if e['evidence_id']==evidence_id]
        if len(matches)!=1:raise ValueError('Unknown observed evidence ID')
        if type(start_character) is not int or start_character<0 or type(max_characters) is not int or not 1<=max_characters<=6000:
            raise ValueError('Invalid evidence character page')
        text=encode(matches[0])
        page=text[start_character:start_character+max_characters]
        # Bound escaped wire bytes, preserving character offsets and exact text.
        while len(encode(page).encode()) > 8000:
            page=page[:-1]
        return {'original_evidence_id':evidence_id,'sha256':hashlib.sha256(text.encode()).hexdigest(),
                'start_character':start_character,'total_characters':len(text),
                'text':page,'returned_characters':len(page),'next_character':start_character+len(page),
                'has_more':start_character+len(page)<len(text)}

    async def read_artifact(self, artifact_id: str, start_line: int = 1, max_lines: int = 80):
        if artifact_id not in self.artifacts:
            raise ValueError("Artifact not in the public input inventory")
        if not isinstance(start_line,int) or start_line < 1 or not isinstance(max_lines,int) or not 1 <= max_lines <= 200:
            raise ValueError("Invalid line range")
        path = self.artifacts[artifact_id]
        text = self._artifact_text(path)
        lines = text.splitlines()
        return {"artifact_id":artifact_id,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                "total_lines":len(lines),"lines":[{"line":i+1,"text":lines[i]} for i in range(start_line-1,min(len(lines),start_line-1+max_lines))]}

    @staticmethod
    def _artifact_text(path):
        if path.suffix.lower()==".pdf":
            binary = shutil.which("pdftotext")
            if not binary:
                raise RuntimeError("PDF text extraction unavailable; supply a provenance-linked text artifact")
            text = subprocess.run([binary,"-layout",str(path),"-"],check=True,capture_output=True,timeout=30).stdout.decode("utf-8",errors="replace")
        else:
            text = path.read_text(encoding="utf-8")
        return text

    async def search_artifacts(self, queries: list[str], artifact_ids: list[str] | None = None, max_matches: int = 12):
        if not isinstance(queries,list) or not 1<=len(queries)<=10 or any(not isinstance(q,str) or not q.strip() or len(q)>80 for q in queries):
            raise ValueError("Provide 1..10 nonempty literal keywords of at most 80 characters")
        ids=list(self.artifacts) if artifact_ids is None else artifact_ids
        if not isinstance(ids,list) or any(a not in self.artifacts for a in ids):
            raise ValueError("Artifact not in the public input inventory")
        if type(max_matches) is not int or not 1<=max_matches<=30:raise ValueError("max_matches must be 1..30")
        matches=[];total=0;sources={}
        for aid in ids:
            path=self.artifacts[aid];sources[aid]=hashlib.sha256(path.read_bytes()).hexdigest()
            for line_no,line in enumerate(self._artifact_text(path).splitlines(),1):
                offsets=[line.casefold().find(q.casefold()) for q in queries]
                offsets=[i for i in offsets if i>=0]
                if not offsets:continue
                total+=1
                if len(matches)>=max_matches:continue
                start=max(0,min(offsets)-100);end=min(len(line),start+600)
                matches.append({"artifact_id":aid,"line":line_no,"text":line[start:end],
                                "start_character":start+1,"line_truncated":start>0 or end<len(line)})
        return {"queries":queries,"source_hashes":sources,"total_matching_lines":total,
                "matches":matches,"matches_truncated":total>len(matches),
                "scope":"literal search of supplied text only; read_artifact retrieves surrounding lines"}

    async def profile_dataset(self,view: str = "working"):
        df = self._frame(view)
        return {"view":view,"rows":len(df),"columns":[{"name":c,"dtype":str(df[c].dtype),"missing":int(df[c].isna().sum()),
                                            "unique":int(df[c].nunique())} for c in df.columns],
                "split_counts":df["split"].value_counts().to_dict() if "split" in df else None,
                "split_like_columns":{c:df[c].astype(str).value_counts().head(20).to_dict() for c in df if any(k in c.lower() for k in ('split','partition','fold'))},
                "reconstruction_ready":self.ctx.task_schema is not None,
                "notice":"Column names and labels are observations; split-like names alone do not establish original run membership."}

    async def inspect_records(self, row_indices: list[int], columns: list[str] | None = None, view: str = "working"):
        df = self._frame(view)
        if not isinstance(row_indices,list) or not 1 <= len(row_indices) <= 20 or any(type(i) is not int or i<0 or i>=len(df) for i in row_indices):
            raise ValueError("Provide 1..20 valid original row positions")
        columns = list(df.columns) if columns is None else columns
        return {"rows":[{"row_index":i,"values":json.loads(df.loc[i,columns].to_json())} for i in row_indices]}

    async def reconstruct(self, column_mapping: dict | None = None, schema: dict | None = None,
                          split_values: dict | None = None, mapping_evidence_ids: list[str] | None = None):
        df = pd.read_csv(self.original_path)
        mapping = column_mapping or {}
        if not isinstance(mapping,dict) or any(not isinstance(k,str) or not isinstance(v,str) or not v for k,v in mapping.items()):
            raise ValueError('column_mapping must be original_column:new_column strings; profile raw columns first')
        if any(c not in df.columns for c in mapping):
            raise ValueError('Unknown original column in column_mapping; direction is original -> new. Available: '+str(list(df.columns)))
        if any(mapping.get(c,c) in {'sequence','split','substrate_smiles'} for c in ('release_file','release_row') if c in df):
            raise ValueError('Release provenance cannot be renamed into a scientific sequence/substrate or membership column')
        df = df.rename(columns=mapping)
        if df.columns.duplicated().any():
            raise ValueError("Mapping creates duplicate columns")
        split_values = split_values or {}
        if schema is not None and not isinstance(schema,dict):
            raise ValueError('schema must be a TaskSchema object or null; read get_tool_contract')
        if not isinstance(split_values,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in split_values.items()):
            raise ValueError('split_values must be observed_label:canonical_label strings, not label:array; use {} if no conversion is needed')
        if split_values:
            split_column = (schema or {}).get("split_field") or "split"
            if split_column not in df:
                raise ValueError('No mapped split column '+str(split_column)+'. Omit split_values if membership is missing; never invent it. Mapped columns: '+str(list(df.columns)))
            observed=set(df[split_column].dropna().astype(str))
            if not set(split_values).issubset(observed) or any(v not in {"train","val","test"} for v in split_values.values()):
                raise ValueError('Only observed labels may map to train/val/test. Observed: '+str(sorted(observed))+'; no dev label may be invented.')
            if any(k!=v for k,v in split_values.items()) and not self.valid_evidence(mapping_evidence_ids):
                raise ValueError('Nonidentity split remapping requires successful mapping_evidence_ids from release/code evidence. Canonical labels need no remapping.')
            df[split_column] = df[split_column].map(lambda v:split_values.get(str(v),v))
        target = Path(self._temp.name)/f"working_{uuid.uuid4().hex}.csv"
        # Build in a fresh context, commit only when both stages succeed.
        df.to_csv(target,index=False)
        candidate = AgentContext(dataset_path=str(target),config=self.config,metadata=dict(self.ctx.metadata))
        if schema is None:
            task_schema = await SchemaAgent(config=self.config).run(candidate)
        else:
            if not isinstance(schema,dict) or set(schema)-set(TaskSchema.model_fields):
                raise ValueError('Unknown TaskSchema keys; use get_tool_contract("reconstruct"). Required key task_type; field objects use dtype/role, not type.')
            for f in schema.get('fields',[]):
                from ..models.schema import FieldSchema
                if not isinstance(f,dict) or set(f)-set(FieldSchema.model_fields):
                    raise ValueError('Unknown field schema keys; use name/dtype/role and the exact get_tool_contract schema, or schema=null')
            task_schema = TaskSchema(**schema)
            if task_schema.split_field is not None and task_schema.split_field not in df:
                raise ValueError('schema.split_field is absent after column mapping; missing membership must not be invented')
            names = {f.name for f in task_schema.fields}
            if not names.issubset(df.columns):
                raise ValueError("Schema refers to columns absent from the mapped table")
            if not {*task_schema.label_fields,*task_schema.source_fields}.issubset(df.columns):
                raise ValueError("Schema label/source fields refer to absent columns")
            for group in task_schema.entity_groups:
                if not {group.key_field,*group.auxiliary_fields}.issubset(df.columns):
                    raise ValueError("Entity group refers to absent columns")
            candidate.task_schema = task_schema
        provenance={mapping.get(c,c) for c in ('release_file','release_row') if c in pd.read_csv(self.original_path,nrows=0).columns}
        for f in task_schema.fields:
            if f.name in provenance:f.role=FieldRole.META;f.entity_type=None
        task_schema.source_fields=[c for c in task_schema.source_fields if c not in provenance]
        task_schema.entity_groups=[g for g in task_schema.entity_groups if g.key_field not in provenance]
        for g in task_schema.entity_groups:g.auxiliary_fields=[c for c in g.auxiliary_fields if c not in provenance]
        task_schema.metadata['provenance_only_fields']=sorted(provenance)
        split = task_schema.split_field
        task_schema.num_train = int((df[split]=="train").sum()) if split in df else 0
        task_schema.num_test = int((df[split]=="test").sum()) if split in df else 0
        task_schema.num_val = int((df[split]=="val").sum()) if split in df else 0
        entities = await EntityAgent(config=self.config).run(candidate)
        for key in ("all_findings","scan_complete","candidate_decisions"):
            candidate.metadata.pop(key,None)
        for key in list(candidate.metadata):
            if key.startswith("error_leakage_"):
                candidate.metadata.pop(key)
        self.ctx = candidate
        self.findings = []
        self.reviewed = False
        return {"schema":task_schema,"entity_counts":{k:len(v) for k,v in entities.entities.items()},
                "column_mapping":mapping,"split_value_mapping":split_values,"mapping_evidence_ids":mapping_evidence_ids or [],
                "limitation":"Heuristic entity grouping; supplied schema and mappings are agent hypotheses, not external validation."}

    async def compare_sequences(self, row_a: int, row_b: int, column: str = "sequence"):
        df = self._frame()
        if any(type(i) is not int or i<0 or i>=len(df) for i in (row_a,row_b)):
            raise ValueError("Invalid row position")
        if column not in df or df.loc[[row_a,row_b],column].isna().any():
            raise ValueError("Sequence evidence unavailable")
        return SequenceAligner().compute_identity(str(df.loc[row_a,column]),str(df.loc[row_b,column]))

    async def compare_sources(self, values: list[str]):
        detector = SourceOverlapDetector()
        return {"normalized":[detector.normalize_doi(v) for v in values],
                "limitation":"Text/DOI normalization only; no external alias resolution."}

    async def normalize_substrates(self, values: list[str]):
        normalizer = SubstrateNormalizer()
        return [normalizer.normalize(v) for v in values]

    async def compare_reactions(self, reaction_a: str, reaction_b: str):
        return ReactionSimilarity().compute_similarity(reaction_a,reaction_b)

    async def scan_dependencies(self):
        self._require_reconstruction()
        self.findings = await ParallelLeakageScanner(config=self.config).scan(self.ctx)
        self.ctx.metadata["all_findings"] = self.findings
        self.reviewed = False
        self.ctx.risk_report = None
        rebuild_confirmed_graph(self.ctx, [])
        return {"candidates":self.findings,"scan_complete":self.ctx.metadata["scan_complete"],
                "rule_coverage":self.ctx.metadata.get("rule_coverage",[]),
                "coverage_complete":self.ctx.metadata.get("coverage_complete",False),
                "errors":{k:v for k,v in self.ctx.metadata.items() if k.startswith("error_leakage_")},
                "limitations":["Candidates are not protocol-relative verdicts.",
                               "Legacy detectors summarize some groups with representative records; this is not exhaustive pair-level recall.",
                               "Cross-database literature duplication detector is not implemented."]}

    async def verify_audit_policy(self):
        if not self.verification_enabled:
            raise ValueError("Independent policy verification is disabled in this experimental condition")
        if self.policy is None:
            raise ValueError("No caller-supplied audit_policy. A model cannot invent the benchmark's target.")
        from .policy_verification import verify_policy
        self.policy_verification = verify_policy(self.original_path, self.policy)
        return self.policy_verification

    async def assess_findings(self, decisions: list[dict]):
        if "scan_complete" not in self.ctx.metadata:
            raise ValueError("Scan dependencies first")
        lookup = {f.finding_id:f for f in self.findings}
        if not isinstance(decisions,list):
            raise ValueError("decisions must be a list")
        seen = set()
        for decision in decisions:
            fid = decision.get("finding_id")
            if fid not in lookup or fid in seen or decision.get("verdict") not in {"confirmed","clean","insufficient"}:
                raise ValueError("Unknown/duplicate candidate or invalid verdict")
            if not self.valid_evidence(decision.get("evidence_ids")) or not decision.get("reasoning"):
                raise ValueError("Every decision requires read evidence IDs and reasoning")
            seen.add(fid)
        # Validate the actual implicated raw records, rather than accepting any
        # successful but unrelated evidence ID as proof of a scientific finding.
        verifications = {}
        if self.policy is not None and self.verification_enabled:
            from .policy_verification import verify_candidates
            candidates = {}
            for decision in decisions:
                finding = lookup[decision["finding_id"]]
                try:
                    test_row = int(finding.test_sample)
                    train_rows = [int(value) for value in finding.train_samples]
                except (TypeError, ValueError):
                    result = {"verdict":"insufficient", "reason":"Candidate IDs cannot be mapped to original CSV row positions."}
                else:
                    candidates[finding.finding_id] = (test_row,train_rows)
                    continue
                verifications[finding.finding_id] = result
            verifications.update(verify_candidates(self.original_path,self.policy,candidates))
            for decision in decisions:
                finding = lookup[decision['finding_id']]
                result = verifications[finding.finding_id]
                if decision["verdict"] != result["verdict"] and decision["verdict"] != "insufficient":
                    raise ValueError("Candidate judgment contradicts independent operational verification: " + finding.finding_id)
        for f in self.findings:
            f.status = "uncertain"
        for decision in decisions:
            f = lookup[decision["finding_id"]]
            if self.policy is not None and self.verification_enabled:
                from .policy_findings import apply_policy_judgment
                apply_policy_judgment(f, decision["verdict"], self.policy, verifications[f.finding_id])
            else:
                f.status = "uncertain" if decision["verdict"]=="insufficient" else decision["verdict"]
        self.ctx.metadata["candidate_decisions"] = deepcopy(decisions)
        self.ctx.metadata["independent_candidate_verification"] = verifications
        self.reviewed = True
        report = await RiskAgent(config=self.config).run(self.ctx,generate_summary=False)
        rebuild_confirmed_graph(self.ctx,self.findings)
        return {"risk_report":report,"graph_edges":self.ctx.leakage_graph.num_edges,
                "independent_candidate_verification":verifications,
                "verification_scope":"operational_policy_only" if verifications else "not_independently_verified",
                "unassessed_candidates":sorted(set(lookup)-seen)}

    async def propose_repairs(self, strategies: list[str]):
        if not self.reviewed or not self.ctx.metadata.get("scan_complete"):
            raise ValueError("Complete scanning and evidence-cited assessment are required")
        if not any(f.status=="confirmed" for f in self.findings):
            raise ValueError("No confirmed dependency supports a repair")
        supported = {"sequence-cluster","enzyme-family","paper-level","campaign-level","assay-aware"}
        if not strategies or any(s not in supported for s in strategies):
            raise ValueError("Unsupported repair strategy; supported: "+", ".join(sorted(supported)))
        config = deepcopy(self.config)
        config.setdefault("audit",{})["repair_strategies"] = strategies
        repair = RepairAgent(config=config)
        old = self.ctx.config
        self.ctx.config = config
        try:
            result = await repair.run(self.ctx)
        finally:
            self.ctx.config = old
        return {"repair":result,"original_files_modified":False,
                "independent_full_reaudit":False,"residual_count_scope":"selected grouping constraint only"}
