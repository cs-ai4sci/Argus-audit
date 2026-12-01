"""Keep a verified operational relation separate from a detector's hypothesis."""
from ..models.policy import AuditPolicy
from ..models.report import LeakageFinding


def apply_policy_judgment(finding: LeakageFinding, verdict: str, policy: AuditPolicy, verification=None) -> None:
    """Verification of policy keys does not authenticate a candidate's mechanism.

    Preserve original detector classification separately before using confirmed
    to mean a prohibited operational relation on its implicated records.
    """
    if not finding.original_candidate_type:
        finding.original_candidate_type = finding.leakage_type
        finding.original_candidate_subtype = finding.leakage_subtype
        finding.original_candidate_description = finding.description
    finding.verification_scope = 'caller_policy_relation_on_implicated_original_rows'
    finding.policy_verification = verification or {}
    finding.status = 'uncertain' if verdict == 'insufficient' else verdict
    if verdict == 'confirmed':
        finding.leakage_type = 'policy_dependency'
        finding.leakage_subtype = policy.criterion
        finding.description = f"The implicated original records violate caller policy {policy.policy_id} ({policy.criterion}); original detector hypotheses are retained separately."
    else:
        finding.leakage_type = finding.original_candidate_type
        finding.leakage_subtype = finding.original_candidate_subtype
        finding.description = finding.original_candidate_description
