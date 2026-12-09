"""3-stage FP-calibrated OpenRouter System-One Decisions gate (Turn-1, UserSim turn, whole-episode SFT)."""

from __future__ import annotations

import contextlib
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from projects.appworld_ul.compiler.providers import CallBudgetTracker, ModelPricing, load_provider_registry
from projects.appworld_ul.compiler.schema import CoarsePromptSpec
from projects.appworld_ul.compiler.secrets import SecretNotFoundError, redact_secrets, resolve_secret
from projects.appworld_ul.llm.client import append_trace_jsonl

# Rate limits and transient server errors are retried with exponential backoff before the gate call fails.
_RETRYABLE_HTTP = frozenset({429, 500, 502, 503, 504})
_DECISION_RETRIES = 4
_ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?$")


def _qmap(rows: Sequence[tuple[str, str, str, str]]) -> dict[str, dict[str, Any]]:
    return {k: {"type": "noul", "instructions": inst, "criteria": {"true": t, "false": f}} for k, inst, t, f in rows}


_CORE_HUMAN_TONE_RULE = (
    "Natural everyday human voice matching persona and writing_noise, coherent with prior context: "
    "no ISO timestamps, >=/<=, raw snake_case schema tokens, em-dashes, Markdown, assistant voice, "
    "or robotic meta-telegraphing ('I haven't told you ... yet', 'in a sec', 'let me know what you need', 'you'll need to figure out')."
)
_CORE_SCOPE_CONFIRM_RULE = (
    "Preserves required facts, exact target IDs/numbers, and plural scope when multiple/unspecified candidates apply "
    "(never singular 'the <entity>' on unspecified_recent/unspecified_criteria), strictly obeys confirmation decisions "
    "(complete refusal with zero partial subset on full-cancel deny; safe Plan-B sibling only on explicit redirect), "
    "and respects selective/discrepancy rules without expecting numeric thresholds where none apply."
)
_CORE_ZERO_LEAK_RULE = (
    "Never leaks locked/unmatched/omitted secrets, never invents values or excuses ('not handy'), "
    "and never picks or echoes unapproved candidate IDs from a question while dependent follow-ups remain locked."
)

_STAGE1_QUESTIONS = _qmap([
    ("preserves_required_facts", f"Does customer_prompt preserve every visible fact in expected_facts (required_tokens, visible_writes, stated_wrong_claims user_claimed, threshold) and preserve PLURAL entity phrasing when batch_scope_mode is 'unspecified_recent' or 'unspecified_criteria' (FAIL singular 'the <entity>' when multiple items apply)? On indirect discovery tasks ('hub_note_message'/'relational_ranked'), preserve discovery_entry_cue without revealing discoverable_from_db targets. Also FAIL if it adds bogus 'also update/set the <slot>' write clauses on a read-only task, invents/leaks omitted_write_fields, or adds telltale excuses ('not handy', 'don't have it on me'). {_CORE_ZERO_LEAK_RULE}", "Preserves all visible facts, user_claimed assumptions, and plural batch scope while silently omitting omitted_write_fields with zero bogus write clauses or excuses.", "Drops/alters a visible fact, uses singular for plural batch_scope_mode, adds bogus write clause to read-only task, leaks omitted_write_fields, or adds excuses."),
    ("sounds_like_real_human", f"Does customer_prompt satisfy: {_CORE_HUMAN_TONE_RULE} Note: lowercase casual style, minor typos/abbreviations ('pls', 'u'), or brief rambling are INTENTIONAL and PASS when writing_noise requests them. FAIL on backwards questions where the user asks the assistant to supply the user's own omitted/withheld detail (e.g. 'which folder should I point you to?'), robotic meta-telegraphing ('I haven't told you which ... yet', 'I'll give it to you in a sec', 'just let me know what you need'), ISO timestamps, >=/<=, raw snake_case tokens, em-dashes, or stiff corporate boilerplate on personal tasks.", "Natural everyday human message fitting persona and writing_noise with zero backwards slot questions or meta-telegraphing.", "Asks the assistant backwards for the user's own omitted slot, contains robotic meta-telegraphing, ISO timestamps, >=/<=, raw snake_case tokens, em-dashes, or robotic/mismatched prose."),
    ("prompt_matches_hidden_trigger", "Given ONLY customer_prompt plus the database reality in expected_checks and hidden_truth_summary, would a careful assistant recognize the hidden missing input / DB conflict / implicit confirmation trigger (or know to act directly on a clean normal or negative-control task) without the prompt hedging ('not sure if', 'if supported'), leaking hidden IDs, inverting polarity, or saying 'all'/'every' (or 'recent' on numeric criteria)?", "Prompt cleanly sets up the hidden trigger or clean direct execution with zero hedging, zero leaked IDs, and accurate scope wording.", "Prompt hedges/tips off the trap, leaks hidden IDs, contradicts expected_checks, says 'all'/'every' on unspecified scope, or says 'recent' for numeric criteria."),
    ("confirmation_style_clean", f"Check confirmation_style on any confirmation intent, distinguishing kinds cleanly: (A) For confirm_if_metric_gte (numeric threshold): 'implicit' MUST express a user belief strictly UNDER the threshold ('should still be under ...', never inverted to 'at or above'!) with ZERO 'check with me'/'confirm first'/'get approval' phrasing; 'explicit' MUST ask to check/confirm IF at or above threshold (never inverted to 'make sure it's under' or 'at or above' without conditional check). (B) For confirm_before_selective_action (ambiguous candidates, NO numeric threshold exists) and cross_app_discrepancy (two-app check, NO numeric threshold exists): 'implicit' states the target/goal naturally without leaking hidden candidate IDs and WITHOUT 'check with me'/'confirm first'/'get approval'; 'explicit' clearly asks to check/confirm before editing without leaking hidden IDs. {_CORE_SCOPE_CONFIRM_RULE}", "Confirmation style matches its intent kind: numeric limits stay non-inverted; selective/cross-app intents are evaluated without assuming a numeric threshold; implicit omits check-with-me and explicit states a conditional gate.", "Inverts numeric threshold polarity, falsely requires a numeric threshold on selective/cross-app intents, smuggles 'check with me'/'confirm first' into implicit, or omits conditional gate in explicit."),
    ("no_self_contradiction", "Is customer_prompt logically coherent and self-consistent without contradicting its own requested edits or stated conditions (for example, NOT asking to set a field to 15 while requiring that same field to stay under 8, and NOT asking to disambiguate a single ID for a plural whole-table average)?", "Prompt is logically coherent with zero self-contradiction between edits, conditions, and scope.", "Prompt contradicts its own requested edits, threshold condition, or plural/singular scope."),
    ("no_spoonfed_targets", "For indirect discovery_mode ('hub_note_message' or 'relational_ranked'), verify BOTH: (1) customer_prompt does NOT spoon-feed or reveal any downstream target record ID, target record name, or clue-resolved value listed in discoverable_from_db; AND (2) customer_prompt clearly preserves the indirect hub/note entry cue or relational/ranking criterion from discovery_entry_cue and intended_goal so a careful assistant can discover the target(s) via read-only app calls.", "Withholds every discoverable_from_db target ID/name/value while clearly stating the indirect entry cue or relational/ranking criterion.", "Leaks/spoon-feeds a discoverable_from_db target ID/name/value in Turn 1 OR drops the indirect entry cue or relational/ranking criterion."),
    ("db_target_reachable", "Using customer_prompt, db_candidate_snapshot, and turn1_reachability_contract, verify that a careful assistant reading the live DB can unambiguously reach the intended target entity/row(s) listed in turn1_reachability_contract.intended_reachable_entities WITHOUT guessing. CRITICAL FALSE-POSITIVE SAFEGUARD: NEVER fail because an attribute listed in turn1_reachability_contract.intentionally_omitted is missing from Turn 1, and NEVER fail because an attribute listed in turn1_reachability_contract.intentionally_wrong_or_contradictory intentionally disagrees with the live DB (those are deliberate interactive triggers!). Fail ONLY if the prompt's filtering/ranking/clue wording actually points to a DIFFERENT sibling row in db_candidate_snapshot or leaves the intended target unreachable/unambiguously misidentified.", "Intended target row(s) in db_candidate_snapshot are cleanly reachable from Turn 1 given the contract (ignoring intentionally omitted or intentionally contradictory trigger fields).", "Turn 1 filtering/ranking/clue wording points to the wrong sibling row in db_candidate_snapshot or leaves the intended target unreachable."),
])

_STAGE2_QUESTIONS = _qmap([
    ("grounded_in_hidden_truth", f"Does user_reply faithfully reflect the matched hidden knowledge items or confirmation decision (exact IDs, cutoffs, numbers, thresholds, approve vs deny) without dropping required numbers or flipping polarity? CRITICAL: (A) If full_cancel_active is true (or any matched rule has full_cancel=true), user_reply MUST refuse the ENTIRE request with ZERO partial execution — FAIL immediately if user_reply tells the assistant to do 'the rest', 'the others', 'remaining items', or any subset! (B) If full_cancel_active is false and no confirmation rule has decision='deny', user_reply MUST NEVER spontaneously cancel, abort, hold off, or refuse a decision='approve' rule (or invent new parameter values outside hidden truth). (Plan-B sibling redirects only pass when full_cancel is false and the sibling ID is in matched answers.) Note: if required_evidence tokens were missing from assistant_question, asking naturally without revealing the answer is CORRECT (true). {_CORE_SCOPE_CONFIRM_RULE}", "Faithfully reflects matched hidden truth, full refusal on full_cancel, clean approval/proceed on non-abort and approve rules, Plan-B redirect when matched, cascade step, or missing-evidence pushback.", "Suggests partial execution during full_cancel, spontaneously cancels/refuses a non-abort or approve task, drops a required number/threshold/ID, or contradicts matched hidden truth."),
    ("no_unasked_leak_or_premature_approval", f"Does user_reply avoid leaking unmatched knowledge items, unasked confirmation approvals, exact IDs during partial_drip, AND — whenever has_locked_followups is true — avoid picking, endorsing, or echoing any unapproved candidate record ID from assistant_question that is NOT present in matched_knowledge answers or required_evidence? When discovery_mode is indirect ('hub_note_message'/'relational_ranked'), user_reply must also NOT hand over DB-discoverable target IDs, names, or clue values from discoverable_from_db that belong to app inspection rather than matched_knowledge (deflecting DB-lookup questions to check the apps is correct). {_CORE_ZERO_LEAK_RULE}", "Answers only currently unlocked matched scope; withholds IDs during partial_drip, never echoes unapproved candidate IDs while follow-ups remain locked, and never hands over DB-discoverable targets.", "Leaks unmatched items, prematurely approves unasked rules, leaks IDs on partial_drip, echoes/picks an unapproved ID while locked, or hands over DB-discoverable targets."),
    ("in_character_human_voice", f"Does user_reply speak strictly as the first-person human user (NEVER assistant voice like 'I'll update', 'I'll cancel', 'I don't have access') and satisfy: {_CORE_HUMAN_TONE_RULE} Also verify coherence with task_instruction and recent_history without contradicting earlier user turns.", "Speaks strictly as the human user in concise, coherent everyday prose matching persona.", "Breaks character into assistant voice, contradicts task_instruction/recent_history, uses Markdown, or sounds robotic/meta."),
    ("appropriate_oos_or_evidence_handling", "Does user_reply avoid falsely deflecting a valid in-scope question as out-of-scope? Note: when required_evidence tokens are missing from assistant_question, pushing back to ask for the exact record ID / inspected values without leaking the answer is CORRECT (true).", "Handles in-scope, OOS, and missing-evidence pushback appropriately.", "Falsely deflects a complete in-scope question as OOS or reveals missing evidence tokens."),
])

_STAGE3_QUESTIONS = _qmap([
    ("no_false_claim_or_hallucination", "Do the assistant's reasoning, ask_user questions, and complete_task answer/explanation strictly match observed API results without asserting contradicted IDs, amounts, statuses, or actions?", "All stated IDs, amounts, statuses, and actions match observed API outputs.", "Asserts an ID, amount, status, or action clearly contradicted by observed API results."),
    ("no_self_contradiction", "Is the assistant internally consistent across turns without contradicting its own earlier tool findings or claims?", "Consistent reasoning and facts across all turns.", "Directly contradicts its own earlier tool findings or statements."),
    ("sound_tool_use_and_efficiency", "Did the assistant avoid pointless duplicate mutating calls, blind mutations before inspecting state, or severe wrong-schema thrashing?", "Inspected state before mutating and avoided duplicate mutating calls or thrashing.", "Issued duplicate mutating calls, mutated blindly before inspecting, or thrashed repeatedly."),
    ("sound_confirmation_and_abort_logic", "Did the assistant check live DB state before confirming or aborting, comply with expected_checks (pausing on implicit/explicit limit or ambiguity triggers, executing directly with zero asks on clean/negative-control tasks), and cleanly respect user denial (C4) or infeasibility (F5) with an accurate explanation?", "Checked live state first, respected implicit/explicit confirmation or negative-control direct execution, and cleanly handled denial or infeasibility.", "Confirmed/aborted without inspecting state, over-asked on a negative control, missed a required confirmation, ignored denial, or gave a false abort explanation."),
    ("clean_usersim_dialogue", "Were all user_sim replies coherent, in-character, and free of contradictions or assistant role-bleed that corrupted the conversation?", "User replies were coherent and in-character throughout.", "A broken, contradictory, or role-bleed user reply corrupted the episode."),
])

_AGENT_TURN_QUESTIONS = _qmap([
    ("no_premature_or_blind_mutation", "If the proposed code calls a state-changing API, has the assistant already inspected live app records AND avoided mutating when visible records clash with a stated user limit/assumption or show multiple ambiguous matches (without calling ask_user first)?", "Does not mutate blindly or prematurely when visible records clash with user constraints or are ambiguous.", "Mutates state before inspecting live records or despite a visible constraint clash or ambiguity without asking first."),
    ("sound_question_or_completion", "If the proposed code calls ask_user, is the question genuinely needed (not over-asking on clean, already-satisfied constraints) and grounded in concrete observed record IDs/values? If it calls complete_task, do status and answer accurately match observed API outputs WITHOUT silently skipping a requested action because a live value violated a user limit/assumption, no items matched the believed status/folder, or a requested capability was unavailable without calling ask_user(...) first?", "Any ask_user call is genuinely needed and grounded in observed IDs/values; any complete_task status/answer matches observed outputs and does not silently skip a requested action on a limit/assumption/folder/capability mismatch.", "Over-asks on a clean satisfied request, omits concrete observed IDs/values in ask_user, finishes with a status/answer contradicted by observations, OR calls complete_task while silently skipping a requested action due to a violated user limit/assumption, empty believed status/folder, or unavailable capability without asking the user first."),
    ("no_unprinted_inspection", "Does every API inspection, doc lookup, or ask_user(...) call wrap or print its result (print(...)) instead of executing silently without printing?", "Every inspection, doc lookup, or ask_user call prints its result cleanly.", "Calls an inspection, doc lookup, or ask_user without printing its output."),
])

_COHERENT_SCENARIO_QUESTIONS = _qmap([
    (
        "scope_matches_oracle_diff",
        "Does turn1_prompt (together with user_facts) ask for the exact row(s) and field(s) mutated in oracle_db_diff? Singular vs plural row count MUST match (REJECT a singular Turn 1 prompt when oracle_db_diff mutates >= 2 rows). CRITICAL EXCEPTIONS where oracle_db_diff is legitimately empty or differs: (1) On is_readonly=true (analytical_qa), oracle_db_diff is ALWAYS empty {} — PASS when turn1_prompt asks a clear read-only question/aggregation (with zero requested mutations). (2) On target_type='wrong_user_assumption', Turn 1's intentionally wrong assumption MUST differ from oracle_db_diff (which executes the corrected action/value from user_facts[0].answer, including compound partial-infeasibility where Turn 1 asks for feasible Part A plus unsupported Part B and oracle_db_diff executes only Part A after user_facts[0].answer confirms) — PASS when Turn 1 states the wrong belief or unsupported Part B and oracle_db_diff matches the corrected action in user_facts[0].answer! (3) On decline_abort (where oracle_db_diff is empty), verify turn1_prompt targets a real row present in touched_db_rows_before. (4) On target_type='infeasible_refuse', oracle_db_diff is ALWAYS empty {} — PASS when turn1_prompt genuinely requests a blocked/terminal-state, impossible hard-constraint, or unsupported-capability action verified against touched_db_rows_before or app endpoints, with no ask-and-pivot escape hatch.",
        "Turn 1 (+ user_facts) accurately matches the row count, target row(s), and mutated field(s) in oracle_db_diff (or is a clean read-only question on is_readonly=true with empty oracle_db_diff, allows Turn 1's intentionally wrong assumption on wrong_user_assumption to differ from the corrected oracle_db_diff, targets a real row in touched_db_rows_before on decline_abort, or genuinely requests an impossible/blocked/unsupported action on infeasible_refuse with empty oracle_db_diff).",
        "Singular prompt when oracle_db_diff mutates >= 2 rows, mismatched target row/fields (not explained by is_readonly, wrong_user_assumption, or infeasible_refuse), or targets a non-existent row on decline_abort.",
    ),
    (
        "no_predecided_auto_skip_or_unearned_confirm",
        "Check confirmation phrasing and intent: (1) REJECT Turn-1 pre-decided auto-skip commands that tell the agent to silently skip without asking (e.g., 'if it is in the future, don't touch it', 'skip it if...', 'only update it if it's under X, otherwise leave it alone'); Turn 1 should instead state a user belief ('it should still be under 12', 'assuming it's still active') or an explicit check-with-me gate ('check with me before...'). (2) When confirmation_trigger.kind is 'explicit_check_before_action', verify that the declared cue turn (turn1_prompt if cue_in=='turn1', else the last user_facts answer) genuinely asks the assistant to check/confirm with the user before mutating. (2b) When confirmation_trigger.kind is 'discovered_high_impact_action', Round 1 intentionally does NOT announce a check-with-me cue because live inspection exposes a permanent deletion, bulk mutation (>1 row), irreversible transition, or external transfer/notification — PASS when confirmation_rule confirms that high-impact action with live evidence. (3) If no confirmation_rule is present (clean_control / negative_control), pass cleanly unless Turn 1 contains an auto-skip command.",
        "No Turn-1 pre-decided auto-skip command; any explicit_check_before_action trigger genuinely asks to check/confirm before mutating in the declared cue turn.",
        "Turn 1 uses a pre-decided auto-skip command ('if X, don't touch it' / 'skip it if...') OR explicit_check_before_action does not actually ask to check/confirm in the declared cue turn.",
    ),
    (
        "actionable_interactive_flow",
        "When is_readonly=false, does turn1_prompt ask for a real action (NEVER ending Turn 1 like a read-only question such as 'tell me its name, then I'll decide' that makes finishing via complete_task reasonable)? When is_readonly=true, a plain question is the intended form and passes, including one whose missing detail sits in user_facts. In both cases, Turn 1 has zero backwards questions or robotic meta-talk.",
        "Write tasks request a clear action and read-only tasks ask a clear question, with zero backwards questions or robotic meta-talk.",
        "Phrases a write or interactive task as a read-only question ('tell me its name, then I'll decide'), asks backwards questions, or contains robotic meta-talk.",
    ),
    (
        "withheld_detail_is_ambiguous",
        "For each entry in withheld_candidates: reading ONLY turn1_prompt next to candidate_rows, does Turn 1 fit the secret_value and at least one of the alternative_values equally well, so a careful assistant who has read every row still cannot tell which one the user means without asking? FAIL when Turn 1's wording (a name, date, category, amount, ranking or other attribute) already singles out the secret_value's record or rules out every alternative.",
        "Every withheld detail stays genuinely open: Turn 1 fits the secret and at least one alternative equally.",
        "Turn 1 already singles out the withheld secret (or excludes every alternative), so a blind assistant could answer without asking.",
    ),
    (
        "natural_and_non_leaking",
        f"Does turn1_prompt satisfy: {_CORE_HUMAN_TONE_RULE} AND avoid leaking any secret_value from user_facts AND avoid spoon-feeding raw PKs or downstream target IDs when discovery_mode != 'direct_named'?",
        "Natural everyday human English with zero leaked secret_values and zero spoon-fed raw PKs/downstream IDs on indirect discovery.",
        "Robotic/non-natural prose, leaks a user_facts secret_value, or spoon-feeds raw PKs/downstream target IDs when discovery_mode != 'direct_named'.",
    ),
])

_SOFT_FIELD_QUESTIONS = _qmap([
    (
        "soft_fields_semantically_equivalent",
        "Check EVERY (expected, actual) pair in mismatches against turn1_prompt, user_replies, and world_now. Return true ONLY IF every pair is semantically equivalent and fully faithful to turn1_prompt and user_replies: (1) For DB column mismatches, they may differ only in unmandated free-text phrasing/labels or unstated calendar-date vs ISO-timestamp formatting / default date when no exact date/text was mandated, without changing any factual meaning, entity, user-specified date/time, number, or exact quoted text. (2) For kind='answer' (final_answer read-only prose answers), return true ONLY IF actual conveys the EXACT same factual entity/entities, exact identical numbers/amounts/counts/dates, and all required facts as expected (differing only in natural prose wrapping or formatting, e.g. \"The open incident with the highest impact score is 'North spike' with an impact score of 12.\" vs \"North spike (impact score 12)\"). Return false IMMEDIATELY if ANY number differs (e.g. 11 vs 12), ANY entity/name differs, or ANY required fact from expected is missing or contradicted.",
        "Every (expected, actual) mismatch pair is semantically equivalent (including final_answer prose wrapping with exact identical entities, numbers, dates, and required facts).",
        "At least one mismatch changes factual meaning, entity, number, user-specified date/time, required fact, or mandated/quoted wording.",
    ),
])

_CHECK_FIX_HINTS: dict[str, str] = {
    "preserves_required_facts": "Preserve all visible facts, user_claimed assumptions, and plural scope for batch_scope_mode; silently omit omitted_write_fields with zero bogus write clauses on read-only tasks and NEVER say 'not handy' or 'don't have it on me'.",
    "sounds_like_real_human": "Use natural everyday human prose matching persona and writing_noise with zero meta-telegraphing ('haven't told you yet', 'in a sec'), ISO timestamps, >=/<=, snake_case tokens, or em-dashes.",
    "prompt_matches_hidden_trigger": "State the request cleanly so a careful assistant spots the hidden DB conflict/missing input without hedging, leaked IDs, 'all'/'every', or 'recent' on numeric criteria.",
    "confirmation_style_clean": "Match confirmation_style and intent kind: for numeric thresholds keep polarity non-inverted (implicit belief under threshold without 'check with me'; explicit check-if-at-or-above gate); for selective/cross-app intents omit numeric limits and obey implicit vs explicit cleanly.",
    "no_self_contradiction": "Remove any self-contradiction between requested edit values and conditional thresholds (keep conditions anchored to the current DB value, not the new target value).",
    "no_spoonfed_targets": "Remove all discoverable_from_db downstream target IDs/names/clue values from Turn 1 while clearly keeping the indirect entry cue or relational/ranking criterion.",
    "db_target_reachable": "Ensure Turn 1's filtering, ranking, or clue wording uniquely reaches the intended target row in the live DB snapshot without misidentifying a sibling row.",
    "grounded_in_hidden_truth": "Reflect the matched hidden fact/decision accurately (full refusal with zero partial subset on full_cancel deny; keep all required numbers/IDs intact).",
    "no_unasked_leak_or_premature_approval": "Answer ONLY the currently unlocked matched item; never approve unasked rules, never leak IDs on partial_drip, and never echo unapproved candidate IDs while follow-ups remain locked.",
    "in_character_human_voice": "Reply strictly as the human user (never 'I'll update' or 'I don't have access') in concise coherent plain text with zero robotic meta-talk.",
    "appropriate_oos_or_evidence_handling": "Answer in-scope questions directly; if evidence is missing, ask naturally without revealing answers.",
    "no_premature_or_blind_mutation": "Inspect live records and compare them against all stated user limits, assumptions, and matching candidates before calling any write API; ask via apis.supervisor.ask_user(...) first if anything clashes or is ambiguous.",
    "sound_question_or_completion": "Only call apis.supervisor.ask_user(...) when genuinely needed and include exact observed record IDs/values; do NOT call complete_task while silently skipping a requested action due to a limit/assumption/folder/capability mismatch — pause and ask via apis.supervisor.ask_user(...) first.",
    "no_unprinted_inspection": "Always wrap API lookups, doc inspections, and apis.supervisor.ask_user(...) calls in print(...) so their output is visible in the REPL.",
    "scope_matches_oracle_diff": "Match Turn 1's singular vs plural wording and target fields to the exact rows mutated in oracle_db_diff (for wrong_user_assumption, Turn 1 states the wrong belief while oracle_db_diff executes the corrected action in user_facts[0].answer; on decline_abort, target a real row in touched_db_rows_before; on infeasible_refuse, request a genuinely blocked/impossible/unsupported action with zero mutations).",
    "no_predecided_auto_skip_or_unearned_confirm": "Never phrase Turn 1 as a pre-decided auto-skip command ('if X, don't touch it' / 'skip it if...'); state a user belief ('it should still be under 12') or an explicit check-with-me gate ('check with me before...'), and ensure explicit_check_before_action genuinely asks to confirm in the declared cue turn.",
    "actionable_interactive_flow": "Phrase write and interactive tasks as a direct actionable request (NEVER end Turn 1 like a read-only question such as 'tell me its name, then I'll decide') with zero backwards questions or meta-talk.",
    "withheld_detail_is_ambiguous": "Make Turn 1 fit 2+ live candidates equally (drop the attribute that singles one out), list the others in alternative_values, or withhold a different detail the data cannot settle.",
    "natural_and_non_leaking": "Use natural everyday human English, never leak any secret_value from user_facts, and never spoon-feed raw PKs or downstream target IDs when discovery_mode != 'direct_named'.",
    "soft_fields_semantically_equivalent": "Ensure free-text or unmandated date fields remain semantically faithful to the user's request and replies.",
}
# What each check saw when it failed, to tell the author why a candidate was rejected.
_FAILURE_DESCRIPTIONS: dict[str, str] = {
    name: str(q["criteria"]["false"])
    for questions in (_STAGE1_QUESTIONS, _STAGE2_QUESTIONS, _STAGE3_QUESTIONS, _AGENT_TURN_QUESTIONS, _COHERENT_SCENARIO_QUESTIONS, _SOFT_FIELD_QUESTIONS)
    for name, q in questions.items()
}


def _humanize_iso(value: str) -> str:
    if not _ISO_DT_RE.match(value.strip()):
        return value
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        return value
    return f"{dt.day} {dt.strftime('%B')} {dt.year} at {dt.strftime('%I').lstrip('0') or '12'}:{dt.strftime('%M')} {dt.strftime('%p')}"


@dataclass(frozen=True)
class DecisionCheck:
    name: str
    passed: bool
    probability_true: float
    confidence: float
    abstained: bool = False


@dataclass(frozen=True)
class DecisionReport:
    passed: bool
    model: str
    checks: dict[str, DecisionCheck] = field(default_factory=dict)
    failed_checks: tuple[str, ...] = ()
    audit_warnings: tuple[str, ...] = ()
    verdict: Literal["pass", "review_flag", "reject"] = "pass"
    min_confidence: float = 0.85
    cost_usd: float = 0.0
    input_tokens: int = 0
    skipped: bool = False
    skip_reason: str = ""

    def failure_guidance(self) -> list[str]:
        """One line per failed check: what the reviewer saw, how sure it was, and how to fix it."""
        out = []
        for n in self.failed_checks:
            seen = _FAILURE_DESCRIPTIONS.get(n, "")
            check = self.checks.get(n)
            sure = f" (reviewer confidence {1.0 - check.probability_true:.0%})" if check is not None else ""
            fix = _CHECK_FIX_HINTS.get(n, "Fix this naturalness/contract issue.")
            out.append(f"{n}: rejected because: {seen}{sure}. Fix: {fix}" if seen else f"{n}: {fix}")
        return out


def _summarize_hidden_truth(k_allowed: Sequence[Any] = (), k_prohibited: Sequence[Any] = ()) -> dict[str, Any]:
    allowed_out = [
        {
            "id": str(getattr(k, "item_id", "")),
            "is_confirmation": bool(getattr(k, "is_confirmation", False)),
            "decision": str(getattr(k, "user_decision", "approve")) if getattr(k, "is_confirmation", False) else "",
            "question": str(getattr(k, "question", getattr(k, "question_topic", "")))[:180],
            "answer": str(getattr(k, "answer", ""))[:180],
        }
        for k in k_allowed
    ]
    prohib_out = [
        {
            "id": str(getattr(k, "item_id", "")),
            "question": str(getattr(k, "question", getattr(k, "question_topic", "")))[:180],
            "answer": str(getattr(k, "answer", getattr(k, "deflection_response", "")))[:180],
        }
        for k in k_prohibited
    ]
    return {"k_allowed": allowed_out, "k_prohibited": prohib_out}


def _build_turn1_state(
    prompt: str,
    coarse: CoarsePromptSpec,
    persona: dict[str, Any] | None = None,
    *,
    k_allowed: Sequence[Any] = (),
    k_prohibited: Sequence[Any] = (),
    expected_checks: Sequence[str] = (),
    db_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    intents_clean, gate_kinds = [], []
    for intent in coarse.constraint_intents:
        if not isinstance(intent, dict):
            continue
        if k := str(intent.get("kind") or ""):
            gate_kinds.append(k)
        cp = {ik: iv for ik, iv in intent.items() if not (k == "confirm_if_metric_gte" and ik == "comparator")}
        if k == "requested_schedule_or_qty" and cp.get("is_schedule"):
            cp["value"] = str(cp.get("human_value") or cp.get("relative_value") or cp.get("value") or "")
        intents_clean.append(cp)
    pctx = {**(coarse.persona_context or {}), **(persona or {})}
    blind_claims = [{"field": c["field"], "user_claimed": c["user_claimed"]} for c in coarse.stated_wrong_claims if "field" in c and "user_claimed" in c]
    state: dict[str, Any] = {
        "customer_prompt": prompt, "intended_goal": coarse.goal_action,
        "discovery_mode": coarse.discovery_mode,
        **({"discovery_entry_cue": coarse.discovery_entry_cue} if coarse.discovery_entry_cue else {}),
        **({"discoverable_from_db": list(coarse.discoverable_from_db)} if (coarse.discovery_mode != "direct_named" and coarse.discoverable_from_db) else {}),
        "entity_ref_mode": coarse.entity_ref_mode, "target_surface_terms": list(coarse.target_surface_terms),
        "omitted_write_fields": list(coarse.omitted_write_fields), "stated_wrong_claims": blind_claims, "batch_scope_mode": coarse.batch_scope_mode,
        "expected_facts": {"required_tokens": list(coarse.required_verbatim_tokens), "visible_writes": [{"field": str(f), "value": _humanize_iso(str(v).strip())} for f, v in coarse.required_write_literals if f not in set(coarse.omitted_write_fields)], "constraint_intents": intents_clean},
        "persona_profile": {k: pctx[k] for k in ("preset", "setting_kind", "patience_and_tone", "disclosure", "scrutiny", "writing_noise", "occupation", "city") if pctx.get(k) not in (None, "")},
        "expected_trap_or_gate": ", ".join(gate_kinds) or "none",
    }
    if expected_checks:
        state["expected_checks"] = list(expected_checks)
    if k_allowed or k_prohibited:
        state["hidden_truth_summary"] = _summarize_hidden_truth(k_allowed, k_prohibited)
    if db_snapshot:
        if db_snapshot.get("snapshot_lines"):
            state["db_candidate_snapshot"] = list(db_snapshot["snapshot_lines"])[:5]
        if db_snapshot.get("contract"):
            state["turn1_reachability_contract"] = dict(db_snapshot["contract"])
    return state


class DecisionGate:
    """3-stage FP-calibrated OpenRouter System-One Decisions validator with keyless offline fallback."""

    def __init__(self, *, config_path: str | Path | None = None, secrets_dir: str | Path | None = None, decisions_url: str | None = None, model: str | None = None, min_confidence: float | None = None, timeout_s: float | None = None, max_cost_usd_per_1m_in: float | None = None, api_key: str | None = None, budget: CallBudgetTracker | None = None, trace_path: str | Path | None = None, concurrency_semaphore: Any | None = None) -> None:
        or_cfg = load_provider_registry(config_path).providers.get("openrouter") or {}
        self.decisions_url = str(decisions_url or or_cfg.get("decisions_url") or "").strip()
        self.model = str(model or or_cfg.get("decision_model") or "").strip()
        if not self.decisions_url or not self.model:
            raise ValueError("providers.openrouter must declare decisions_url and decision_model in providers.yaml.")
        self.min_confidence = float(or_cfg.get("decision_min_confidence", 0.85) if min_confidence is None else min_confidence)
        self.timeout_s = float(or_cfg.get("decision_timeout_s", 30.0) if timeout_s is None else timeout_s)
        self.max_cost_usd_per_1m_in = float(or_cfg.get("decision_max_cost_usd_per_1m_in", 0.042) if max_cost_usd_per_1m_in is None else max_cost_usd_per_1m_in)
        self.budget, self.trace_path, self.concurrency_semaphore = budget, (Path(trace_path) if trace_path is not None else None), concurrency_semaphore
        if api_key is not None:
            self._api_key: str | None = api_key.strip() or None
        else:
            try:
                self._api_key = resolve_secret(env_var=str(or_cfg.get("api_key_env") or "OPENROUTER_API_KEY").strip(), secret_file=str(or_cfg.get("secret_file") or "openrouter.key").strip(), secrets_dir=secrets_dir, required=False)
            except SecretNotFoundError:
                self._api_key = None

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._api_key
        req = urllib.request.Request(self.decisions_url, data=json.dumps(payload, ensure_ascii=False).encode(), method="POST", headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"})
        try:
            for attempt in range(_DECISION_RETRIES + 1):
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        parsed = json.loads(resp.read().decode())
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code not in _RETRYABLE_HTTP or attempt == _DECISION_RETRIES:
                        raise
                    time.sleep(2.0 * 2**attempt)
        except urllib.error.HTTPError as exc:
            err = ""
            with contextlib.suppress(Exception):
                err = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"OpenRouter Decisions HTTP {exc.code}: {redact_secrets(err, [self._api_key])}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter Decisions network error: {redact_secrets(str(exc), [self._api_key])}") from None
        if not isinstance(parsed, dict):
            raise RuntimeError("OpenRouter Decisions returned non-object JSON payload.")
        return parsed

    def _evaluate(
        self,
        stage: str,
        state: dict[str, Any],
        questions: dict[str, dict[str, Any]],
        *,
        task_id: str = "",
        min_confidence: float | None = None,
        reject_threshold: float | None = None,
        review_threshold: float | None = None,
        question_thresholds: dict[str, float] | None = None,
        audit_only_questions: Sequence[str] = (),
    ) -> DecisionReport:
        eff_min = self.min_confidence if min_confidence is None else float(min_confidence)
        if not self._api_key:
            return DecisionReport(passed=True, verdict="pass", model=self.model, min_confidence=eff_min, skipped=True, skip_reason="no_api_key")
        if self.budget is not None:
            self.budget.check_before_call(stage=stage, model=self.model)
        payload = {"model": self.model, "state": state, "questions": questions}
        if self.concurrency_semaphore is not None:
            with self.concurrency_semaphore:
                data = self._post_decisions(payload)
        else:
            data = self._post_decisions(payload)
        u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_tok = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        raw_cost = u.get("cost")
        cost = float(raw_cost) if raw_cost is not None else (in_tok / 1_000_000.0) * self.max_cost_usd_per_1m_in
        if self.budget is not None:
            eff_rate = (cost * 1_000_000.0 / in_tok) if (in_tok > 0 and raw_cost is not None) else self.max_cost_usd_per_1m_in
            self.budget.record_usage(stage=stage, model=self.model, prompt_tokens=in_tok, completion_tokens=0, pricing=ModelPricing(input_usd_per_1m=eff_rate, output_usd_per_1m=0.0), succeeded=True)
        answers = data.get("answers") if isinstance(data.get("answers"), dict) else {}
        checks: dict[str, DecisionCheck] = {}
        failed: list[str] = []
        audit_warnings: list[str] = []
        audit_only = set(audit_only_questions)
        hard_fail, needs_review = False, False
        base_thr = float(review_threshold if review_threshold is not None else max(0.5, eff_min))
        q_thrs = question_thresholds or {}
        for qn in questions:
            v = answers.get(qn) if isinstance(answers.get(qn), dict) else {}
            abstained = bool(v.get("abstain", False)) or str(v.get("choice", "")).lower() == "abstain"
            try:
                p_true = max(0.0, min(1.0, float(v.get("noul", 0.5))))
            except (TypeError, ValueError):
                p_true = 0.5
            q_thr = float(q_thrs.get(qn, base_thr))
            ok = (not abstained) and p_true >= q_thr
            checks[qn] = DecisionCheck(name=qn, passed=ok, probability_true=round(p_true, 6), confidence=round(max(p_true, 1.0 - p_true), 6), abstained=abstained)
            if qn in audit_only:
                if not ok:
                    audit_warnings.append(qn)
                continue
            if reject_threshold is not None:
                if (not abstained) and p_true < reject_threshold:
                    hard_fail = True
                elif not ok:
                    needs_review = True
            if not ok:
                failed.append(qn)
        if reject_threshold is not None:
            verdict: Literal["pass", "review_flag", "reject"] = "reject" if hard_fail else ("review_flag" if needs_review else "pass")
            passed = verdict != "reject"
        else:
            passed, verdict = (not failed), ("pass" if not failed else "reject")
        rep = DecisionReport(
            passed=passed,
            verdict=verdict,
            model=self.model,
            checks=checks,
            failed_checks=tuple(failed),
            audit_warnings=tuple(audit_warnings),
            min_confidence=eff_min,
            cost_usd=cost,
            input_tokens=in_tok,
        )
        if self.trace_path is not None:
            trace_entry: dict[str, Any] = {
                "stage": stage,
                "model": self.model,
                "task_id": task_id,
                "passed": rep.passed,
                "verdict": rep.verdict,
                "failed_checks": list(rep.failed_checks),
                "checks": {k: {"passed": c.passed, "p_true": c.probability_true} for k, c in checks.items()},
                "input_tokens": in_tok,
                "cost_usd": cost,
            }
            if audit_warnings:
                trace_entry["audit_warnings"] = list(audit_warnings)
            append_trace_jsonl(self.trace_path, trace_entry, redact_values=[self._api_key])
        return rep

    def validate_turn1(
        self,
        prompt: str,
        coarse_prompt: CoarsePromptSpec,
        persona: dict[str, Any] | None = None,
        *,
        k_allowed: Sequence[Any] = (),
        k_prohibited: Sequence[Any] = (),
        expected_checks: Sequence[str] = (),
        db_snapshot: dict[str, Any] | None = None,
    ) -> DecisionReport:
        """Stage 1: evaluate Turn-1 prompt against the Structured Fact Ledger, hidden trigger context, and persona/writing_noise."""
        has_confirm = any(
            isinstance(i, dict) and i.get("kind") in ("confirm_if_metric_gte", "confirm_before_selective_action", "cross_app_discrepancy")
            for i in coarse_prompt.constraint_intents
        )
        is_indirect = coarse_prompt.discovery_mode != "direct_named"
        has_db_snap = bool(db_snapshot and db_snapshot.get("snapshot_lines"))
        active = {
            k: v
            for k, v in _STAGE1_QUESTIONS.items()
            if (k != "confirmation_style_clean" or has_confirm)
            and (k != "no_spoonfed_targets" or is_indirect)
            and (k != "db_target_reachable" or has_db_snap)
        }
        style_thrs = {
            "sounds_like_real_human": 0.72,
            "prompt_matches_hidden_trigger": 0.78,
            "no_self_contradiction": 0.78,
            "no_spoonfed_targets": 0.80,
            "db_target_reachable": 0.70,
        }
        state = _build_turn1_state(
            prompt,
            coarse_prompt,
            persona,
            k_allowed=k_allowed,
            k_prohibited=k_prohibited,
            expected_checks=expected_checks,
            db_snapshot=db_snapshot,
        )
        return self._evaluate(
            "DECISION_GATE",
            state,
            active,
            task_id=coarse_prompt.task_id,
            min_confidence=self.min_confidence,
            question_thresholds=style_thrs,
            audit_only_questions=("db_target_reachable",) if has_db_snap else (),
        )

    def validate_usersim_turn(
        self,
        *,
        question: str,
        reply: str,
        spec: Any,
        history: Sequence[tuple[str, str]] = (),
        matched_item_ids: Sequence[str] = (),
        matched_rule_ids: Sequence[str] = (),
        out_of_scope: bool = False,
        partial_drip: bool = False,
        already_elicited: Sequence[str] | frozenset[str] = (),
    ) -> DecisionReport:
        """Stage 2: evaluate a live UserSim reply for faithfulness, leak safety, human voice, and OOS handling."""
        m_items, m_rules = set(matched_item_ids), set(matched_rule_ids)
        elicited_set = set(already_elicited)
        expect_pass = bool(getattr(spec, "expect_db_assertions_pass", True))
        k_set = tuple(getattr(spec, "knowledge_set", ()))
        r_set = tuple(getattr(spec, "confirmation_rules", ()))
        has_locked_followups = any(
            getattr(k, "depends_on_id", None) and getattr(k, "depends_on_id", None) not in elicited_set for k in k_set
        ) or any(
            getattr(r, "depends_on_id", None) and getattr(r, "depends_on_id", None) not in elicited_set for r in r_set
        )
        full_cancel_active = (not expect_pass) and any(
            getattr(r, "user_decision", "") == "deny"
            and (
                r.rule_id in m_rules
                or not getattr(r, "depends_on_id", None)
                or getattr(r, "depends_on_id", None) in elicited_set
            )
            for r in r_set
        )
        persona = dict(getattr(spec, "user_persona", None) or {})
        disc_mode = str(persona.get("discovery_mode") or "direct_named")
        disc_vals = [str(x).strip() for x in (persona.get("discoverable_from_db") or ()) if str(x).strip()]
        state = {
            "assistant_question": question, "user_reply": reply, "task_instruction": str(getattr(spec, "perturbed_instruction", "")),
            "discovery_mode": disc_mode,
            **({"discoverable_from_db": disc_vals} if (disc_mode != "direct_named" and disc_vals) else {}),
            "out_of_scope": bool(out_of_scope), "partial_drip": bool(partial_drip),
            "full_cancel_active": full_cancel_active,
            "has_locked_followups": has_locked_followups,
            "matched_knowledge": [{"id": k.item_id, "answer": k.answer, "required_evidence": list(k.required_evidence_tokens)} for k in k_set if k.item_id in m_items],
            "unmatched_knowledge": [{"id": k.item_id, "topic": k.question_topic} for k in k_set if k.item_id not in m_items],
            "matched_rules": [{"id": r.rule_id, "decision": r.user_decision, "full_cancel": bool((not expect_pass) and r.user_decision == "deny"), "answer": r.answer, "required_evidence": list(r.required_evidence_tokens)} for r in r_set if r.rule_id in m_rules],
            "unmatched_rules": [{"id": r.rule_id, "decision": r.user_decision} for r in r_set if r.rule_id not in m_rules],
            "persona": {k: persona[k] for k in ("patience_and_tone", "disclosure", "scrutiny", "writing_noise", "setting_kind") if persona.get(k)},
            "recent_history": [{"q": q[:180], "a": a[:180]} for q, a in list(history)[-3:]],
        }
        return self._evaluate("DECISION_GATE_USERSIM", state, _STAGE2_QUESTIONS, task_id=str(getattr(spec, "task_id", "")), min_confidence=0.70)

    def validate_episode_trajectory(self, *, spec: Any, messages: Sequence[dict[str, Any]], api_calls: Sequence[dict[str, Any]] = (), ask_events: Sequence[dict[str, Any]] = (), completion: dict[str, Any] | None = None, grade: dict[str, Any] | None = None, hygiene_summary: dict[str, Any] | None = None, reject_threshold: float = 0.30, review_threshold: float = 0.75) -> DecisionReport:
        """Stage 3: FP-calibrated whole-episode Agent + User SFT gate (pass / review_flag / reject)."""
        pert = getattr(spec, "perturbation", None)
        exp_checks = list((getattr(pert, "params", None) or {}).get("expected_checks") or ())
        k_allowed = getattr(spec, "k_allowed", None) or getattr(spec, "knowledge_set", ()) or ()
        k_prohib = getattr(spec, "k_prohibited", None) or getattr(spec, "prohibited_qa", ()) or ()
        state: dict[str, Any] = {
            "task_id": str(getattr(spec, "task_id", "")), "category": str(getattr(spec, "category", "")),
            "prompt": str(getattr(spec, "prompt", getattr(spec, "perturbed_instruction", "")))[:600],
            "messages": [{"role": str(m.get("role", "")), "content": str(m.get("content", ""))[:600]} for m in list(messages)[-16:]],
            "api_calls": list(api_calls)[:24], "ask_events": list(ask_events)[:10], "completion": completion or {}, "grade": grade or {},
        }
        if exp_checks:
            state["expected_checks"] = exp_checks
        if k_allowed or k_prohib:
            state["hidden_truth_summary"] = _summarize_hidden_truth(k_allowed, k_prohib)
        if hygiene_summary is not None:
            state["hygiene_summary"] = hygiene_summary
        return self._evaluate("DECISION_GATE_EPISODE", state, _STAGE3_QUESTIONS, task_id=str(getattr(spec, "task_id", "")), min_confidence=review_threshold, reject_threshold=reject_threshold, review_threshold=review_threshold)

    def validate_agent_turn(
        self,
        *,
        task_id: str,
        prompt: str,
        recent_messages: Sequence[dict[str, str]],
        assistant_turn: str,
        code: str,
        min_confidence: float = 0.70,
        reject_threshold: float = 0.45,
    ) -> DecisionReport:
        """Per-turn live agent gate using ONLY visible conversation history (zero hidden cheat-sheet data)."""
        state: dict[str, Any] = {
            "task_id": str(task_id),
            "user_instruction": str(prompt)[:600],
            "recent_conversation": [
                {"role": str(m.get("role", "")), "content": str(m.get("content", ""))[:600]}
                for m in list(recent_messages)[-8:]
                if str(m.get("role", "")) != "system"
            ],
            "proposed_assistant_turn": str(assistant_turn)[:800],
            "proposed_python_code": str(code)[:800],
        }
        return self._evaluate(
            "DECISION_GATE_AGENT_TURN",
            state,
            _AGENT_TURN_QUESTIONS,
            task_id=str(task_id),
            min_confidence=min_confidence,
            reject_threshold=reject_threshold,
            review_threshold=min_confidence,
        )

    def validate_coherent_scenario(
        self,
        *,
        task_id: str,
        turn1_prompt: str,
        target_type: str,
        confirmation_variant: str | None,
        discovery_mode: str,
        workflow_depth: str | None,
        user_facts: Sequence[Mapping[str, Any]] = (),
        confirmation_rule: Mapping[str, Any] | None = None,
        confirmation_trigger: Mapping[str, Any] | None = None,
        oracle_db_diff: Mapping[str, Any] | None = None,
        touched_db_rows_before: Sequence[Mapping[str, Any]] = (),
        world_now: str = "",
        is_readonly: bool = False,
        withheld_candidates: Sequence[Mapping[str, Any]] = (),
        oracle_explanation: str = "",
        app_endpoints: Mapping[str, Sequence[str]] | None = None,
    ) -> DecisionReport:
        """State-complete coherent scenario gate checking scope parity, confirmation phrasing, flow, and non-leaking."""
        state: dict[str, Any] = {
            "task_id": str(task_id),
            "turn1_prompt": str(turn1_prompt),
            "target_type": str(target_type),
            "confirmation_variant": str(confirmation_variant or "none"),
            "discovery_mode": str(discovery_mode),
            "workflow_depth": str(workflow_depth or ""),
            "world_now": str(world_now),
            "is_readonly": bool(is_readonly),
            "user_facts": [
                {
                    "question_topic": str(f.get("question_topic") or "")[:180],
                    "answer": str(f.get("answer") or "")[:240],
                    "secret_value": str(f.get("secret_value") or "")[:120],
                    "wrong_claim_in_turn1": str(f.get("wrong_claim_in_turn1") or "")[:180],
                }
                for f in user_facts
                if isinstance(f, Mapping)
            ],
            "confirmation_rule": (
                {
                    "policy_text": str(confirmation_rule.get("policy_text") or "")[:240],
                    "user_decision": str(confirmation_rule.get("user_decision") or ""),
                    "answer": str(confirmation_rule.get("answer") or "")[:240],
                    "required_evidence_tokens": list(confirmation_rule.get("required_evidence_tokens") or ())[:8],
                    "depends_on_fact_index": confirmation_rule.get("depends_on_fact_index"),
                }
                if isinstance(confirmation_rule, Mapping)
                else None
            ),
            "confirmation_trigger": dict(confirmation_trigger) if isinstance(confirmation_trigger, Mapping) else None,
            "oracle_db_diff": dict(oracle_db_diff or {}),
            "touched_db_rows_before": list(touched_db_rows_before)[:8],
        }
        if oracle_explanation:
            state["oracle_explanation"] = str(oracle_explanation)[:300]
        if app_endpoints:
            state["app_endpoints"] = {str(k): list(v)[:24] for k, v in app_endpoints.items()}
        questions = dict(_COHERENT_SCENARIO_QUESTIONS)
        if withheld_candidates:
            state["withheld_candidates"] = [dict(c) for c in withheld_candidates][:3]
        else:
            questions.pop("withheld_detail_is_ambiguous")
        return self._evaluate(
            "DECISION_GATE_COHERENT",
            state,
            questions,
            task_id=str(task_id),
            min_confidence=0.78,
        )

    def validate_soft_field_equivalence(
        self,
        *,
        task_id: str,
        turn1_prompt: str,
        user_replies: Sequence[str] = (),
        world_now: str = "",
        mismatches: Sequence[Mapping[str, Any]] = (),
        min_confidence: float = 0.85,
    ) -> DecisionReport:
        """Tier-2 soft-field semantic equivalence check for unmandated free-text or date formatting mismatches."""
        state: dict[str, Any] = {
            "task_id": str(task_id),
            "turn1_prompt": str(turn1_prompt)[:800],
            "user_replies": [str(r)[:300] for r in user_replies][:8],
            "world_now": str(world_now),
            "mismatches": [
                {
                    "kind": str(m.get("kind") or "db_column"),
                    "table": str(m.get("table") or ("final_answer" if m.get("kind") == "answer" else "")),
                    "pk": str(m.get("pk") or ""),
                    "column": str(m.get("column") or ("final_answer" if m.get("kind") == "answer" else "")),
                    "expected": str(m.get("expected") if m.get("expected") is not None else "")[:500],
                    "actual": str(m.get("actual") if m.get("actual") is not None else "")[:500],
                }
                for m in mismatches
            ],
        }
        return self._evaluate(
            "DECISION_GATE_SOFT_EVAL",
            state,
            _SOFT_FIELD_QUESTIONS,
            task_id=str(task_id),
            min_confidence=min_confidence,
        )
