#!/usr/bin/env python3
"""
Argus Audit Runner — CLI entry point for the Argus benchmark auditing framework.

Usage:
    python run_audit.py --dataset path/to/data.csv
    python run_audit.py --dataset path/to/data.csv --config config/default.yaml
    python run_audit.py --dataset path/to/data.csv --output report.json

Examples:
    # Run a full audit
    python run_audit.py --dataset tests/fixtures/sample_enzyme_data.csv

    # Quick schema analysis only
    python run_audit.py --dataset tests/fixtures/sample_enzyme_data.csv --phase 1

    # Run without LLM (rule-based only)
    python run_audit.py --dataset tests/fixtures/sample_enzyme_data.csv --no-llm
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Add parent to path for direct script execution
sys.path.insert(0, str(Path(__file__).parent))

from argus.core.orchestrator import ArgusPipeline
from argus.models.report import AuditReport


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def report_to_dict(report: AuditReport) -> dict[str, Any]:
    """Convert AuditReport to a JSON-serializable dict."""
    data = report.model_dump(mode="json")
    # Retain the former summary keys while preserving the complete evidence.
    if data["task_schema"] is not None:
        data["task_schema"]["num_fields"] = len(report.task_schema.fields)
        data["task_schema"]["num_entity_types"] = len(report.task_schema.entity_groups)
    if data["risk_report"] is not None:
        risk = report.risk_report
        data["risk_report"].update(num_findings=len(risk.findings),
                                   num_high_risk=len(risk.high_risk_samples),
                                   num_medium_risk=len(risk.medium_risk_samples))
        for finding in data["risk_report"]["findings"]:
            finding["evidence_count"] = len(finding["evidence_chain"])
    return data


async def main() -> None:
    from datetime import datetime, timezone
    from uuid import uuid4
    from argus.core.provenance import collect_run_manifest

    parser = argparse.ArgumentParser(description="Argus evidence-grounded benchmark auditing")
    parser.add_argument("--dataset", "-d", required=True, help="CSV dataset")
    parser.add_argument("--config", "-c", default=str(Path(__file__).parent / "config/default.yaml"))
    parser.add_argument("--output", "-o", help="Additional JSON report path; must not exist")
    parser.add_argument("--run-dir", help="New run directory; must not exist")
    parser.add_argument("--name", "-n")
    parser.add_argument("--phase", "-p", type=int, choices=[1, 2], default=0)
    parser.add_argument("--no-llm", action="store_true", help="Disable model construction and all model calls")
    parser.add_argument("--mode", choices=["pipeline", "deterministic", "single", "structured_single", "full_argus"], default="pipeline")
    parser.add_argument("--question", help="Required audit question for agent-loop modes")
    parser.add_argument("--artifact", action="append", default=[], metavar="ID=PATH")
    parser.add_argument("--policy", help="JSON AuditPolicy bound to original CSV columns")
    parser.add_argument("--repair", action="store_true", help="Materialize new splits and re-audit the explicit policy")
    parser.add_argument("--repair-strategy", action="append", help="Optional existing strategy; repeat for alternatives")
    parser.add_argument("--seed", type=int, help="Seed for deterministic repair allocation")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)
    agent_loop = args.mode in {"single", "structured_single", "full_argus"}
    if not Path(args.dataset).is_file():
        parser.error("Dataset does not exist")
    if not Path(args.config).is_file():
        parser.error("Configuration does not exist")
    if agent_loop and (args.no_llm or args.phase or not args.question):
        parser.error("Agent-loop modes require --question, enabled LLM, and no --phase")
    import yaml
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        parser.error("Configuration must be a mapping")
    if args.policy:
        from argus.models.policy import AuditPolicy
        try:
            config["audit_policy"] = AuditPolicy.model_validate_json(Path(args.policy).read_text(encoding="utf-8")).model_dump(mode="json")
        except (OSError, ValueError):
            parser.error("Policy must be a readable JSON file matching AuditPolicy")
    if args.repair and (not config.get("audit_policy") or args.phase):
        parser.error("--repair requires an explicit policy and a full audit")
    if args.seed is not None:
        config.setdefault("audit", {})["random_seed"] = args.seed
    artifacts = {}
    for item in args.artifact:
        key, separator, value = item.partition("=")
        if not separator or not key or key in artifacts or not Path(value).is_file():
            parser.error("Each --artifact must be a unique ID=existing_file")
        artifacts[key] = value
    extra_output = Path(args.output) if args.output else None
    if extra_output is not None and extra_output.exists():
        parser.error("Output already exists; choose a new path")
    run_dir = Path(args.run_dir) if args.run_dir else Path(__file__).parent / "outputs/runs" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    if run_dir.exists():
        parser.error("Run directory already exists; choose a new path")
    if extra_output is not None and extra_output.absolute() in {
        (run_dir / "report.json").absolute(), (run_dir / "manifest.json").absolute()
    }:
        parser.error("--output must differ from reserved run artifacts")
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        pipeline = ArgusPipeline(config=config, enable_llm=not (args.no_llm or args.mode == "deterministic"))
        if args.phase:
            if args.phase == 1:
                schema = await pipeline.run_phase_1(args.dataset)
                data = {"task_schema": schema.model_dump(mode="json"), "execution_status": "completed", "phase": 1}
            else:
                schema, registry = await pipeline.run_phase_1_2(args.dataset)
                data = {"task_schema": schema.model_dump(mode="json"), "entity_counts": {
                    key: len(value) for key, value in registry.entities.items()}, "execution_status": "completed", "phase": 2}
        elif agent_loop:
            data = await pipeline.run_comparison(args.dataset, args.question, args.mode, artifacts=artifacts)
        else:
            report = await pipeline.run(args.dataset, benchmark_name=args.name)
            data = report_to_dict(report)
        if args.repair:
            verdict = data.get("audit_verdict") or (data.get("final") or {}).get("verdict")
            if verdict != "confirmed":
                data["repair_reaudit"] = {"status":"not_run", "reason":"No independently supported prohibited dependency was confirmed."}
            else:
                data["repair_reaudit"] = await pipeline.repair_and_reaudit(
                    args.dataset, str(run_dir / "repair_reaudit"), strategies=args.repair_strategy,
                    seed=args.seed if args.seed is not None else 42)
        manifest = collect_run_manifest(args.dataset, pipeline.config, pipeline.llm,
            runtime_mode=args.mode if agent_loop else ("hybrid_pipeline" if pipeline.enable_llm else "deterministic"),
            artifacts=artifacts, seed=pipeline.config.get("audit", {}).get("random_seed"),
            output_path=str(run_dir.resolve()))
        data["run_manifest"] = manifest
        for path, payload in [(run_dir / "report.json", data), (run_dir / "manifest.json", manifest)]:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        if extra_output is not None:
            extra_output.parent.mkdir(parents=True, exist_ok=True)
            with extra_output.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        print(f"Audit artifacts: {run_dir.resolve()}")
        print(f"Execution status: {data.get('execution_status', data.get('status', 'unknown'))}")
        print(f"Rule coverage complete: {data.get('coverage_complete', False)}")
    except Exception as exc:
        with (run_dir / "failure.json").open("x", encoding="utf-8") as stream:
            # Provider exceptions may contain credentials or request contents.
            json.dump({"execution_status": "failed", "error_type": type(exc).__name__}, stream)
        logging.error("Audit failed (%s); see %s", type(exc).__name__, run_dir)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
