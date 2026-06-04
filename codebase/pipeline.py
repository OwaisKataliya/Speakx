"""
Pipeline Runner  –  Project Aurora (SpeakX)
============================================
Single entry point for the full notification pipeline execution.

This module orchestrates the complete Project Aurora pipeline, which transforms
raw user data into personalized, bilingual push notifications optimized for
engagement. It supports flexible stage toggling via config.yaml and CLI arguments.

Reads config.yaml from the project root (or a path you specify with --config)
and runs all stages in sequence without ever typing flags again:

    python codebase/pipeline.py                           # run all enabled stages
    python codebase/pipeline.py --stages ingest,segment   # run subset (overrides yaml)
    python codebase/pipeline.py --skip kb,goals           # skip specific stages
    python codebase/pipeline.py --config my_config.yaml   # use alternate config

Stage order and dependencies:
    ingest  →  kb  →  segment  →  goals  →  theme  →  template
                                           ↘
                                            timing   (independent of theme/template)
    
    schedule (depends on template + timing + segment)
    learn    (depends on all iteration 0 outputs + experiment_results.csv)

Each stage calls the existing module's entry function directly (no subprocess calls).
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# ── Logging Configuration ───────────────────────────────────────────────────────
# Initialize logging with a consistent format for all pipeline output.
# Uses timestamps and log levels to help trace execution and debug issues.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("aurora.pipeline")

# ── All valid stage names in execution order ───────────────────────────────────
# This tuple defines the canonical stage order. Any stage not listed here
# is considered invalid and will trigger an error if specified via CLI.
STAGE_ORDER = ["ingest", "kb", "segment", "goals", "theme", "template", "timing", "schedule", "learn"]


# ════════════════════════════════════════════════════════════════════════════════
# Config Loading Functions
# ════════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    """
    Load and return config.yaml as a dictionary.
    
    Args:
        config_path (str): Path to the YAML configuration file.
    
    Returns:
        dict: Parsed configuration dictionary with all pipeline settings.
    
    Raises:
        SystemExit: If PyYAML is not installed or config file doesn't exist.
    
    Notes:
        - Requires PyYAML to be installed (included in requirements).
        - All relative paths in the config are resolved from the project root.
    """
    try:
        import yaml
    except ImportError:
        print("ERROR: PyYAML is not installed.  Run:  pip install pyyaml")
        sys.exit(1)

    p = Path(config_path)
    if not p.exists():
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger.info("Config loaded from %s", p)
    return cfg


def _p(cfg: dict, key: str) -> str:
    """
    Shorthand utility: get a path string from cfg['paths'][key].
    
    Args:
        cfg (dict): Configuration dictionary loaded from config.yaml.
        key (str): The path key to look up (e.g., 'user_profiles', 'segment_goals').
    
    Returns:
        str: The path value associated with the key.
    
    Raises:
        KeyError: If the key is not found in cfg['paths'].
    """
    return cfg["paths"][key]


# ════════════════════════════════════════════════════════════════════════════════
# Stage Resolution Functions
# ════════════════════════════════════════════════════════════════════════════════

def resolve_stages(
    cfg: dict,
    cli_stages: list[str] | None,
    cli_skip: list[str] | None,
) -> dict[str, bool]:
    """
    Determine which stages to run based on config file and CLI arguments.
    
    Implements a priority hierarchy:
    1. If --stages is given, run ONLY those stages (ignore yaml toggles).
    2. If --skip is given, start from yaml toggles and disable those stages.
    3. Otherwise, use yaml toggles as-is (unknown stages default to True).
    
    Args:
        cfg (dict): Configuration dictionary from config.yaml.
        cli_stages (list[str] | None): Stages specified via --stages flag (comma-separated).
        cli_skip (list[str] | None): Stages specified via --skip flag (comma-separated).
    
    Returns:
        dict[str, bool]: Mapping of stage name to whether it should run.
    
    Example:
        >>> stages = resolve_stages(cfg, ["ingest", "segment"], None)
        >>> # Only ingest and segment will run, all others disabled
    """
    yaml_toggles = cfg.get("stages", {})
    # Start with yaml defaults: if a stage is not in yaml, default to True (run it)
    active = {s: bool(yaml_toggles.get(s, True)) for s in STAGE_ORDER}

    if cli_stages:
        # --stages overrides everything: only run the listed stages
        for s in STAGE_ORDER:
            active[s] = s in cli_stages
    elif cli_skip:
        # --skip disables specific stages; rest stay as yaml says
        for s in cli_skip:
            if s in active:
                active[s] = False
            else:
                print(f"WARNING: Unknown stage in --skip: '{s}'. "
                      f"Valid stages: {', '.join(STAGE_ORDER)}")

    return active


# ════════════════════════════════════════════════════════════════════════════════
# Dependency Checking Functions
# ════════════════════════════════════════════════════════════════════════════════

def _check_dependencies(cfg: dict, stages: dict[str, bool]) -> None:
    """
    Warn and auto-enable dependent stages if their input files are missing.
    
    This function implements the stage dependency graph. If a stage is enabled
    but its required input (generated by another stage) is missing and that
    upstream stage is disabled, this function auto-enables the upstream stage
    and logs a warning.
    
    Dependencies:
    - segment → needs user_profiles.csv (from ingest)
    - goals → needs segment_summary.csv + feature_goal_map.json (from segment + kb)
    - theme → needs user_segments.csv (from segment)
    - template → needs all of: segment_goals, communication_themes, kb outputs
    - timing → needs segment_summary.csv + user_segments.csv (from segment)
    - schedule → needs all of: user_segments, timing_recommendations, message_templates
    - learn → needs all Iteration 0 outputs + experiment_results.csv
    
    Args:
        cfg (dict): Configuration dictionary.
        stages (dict[str, bool]): Stage toggle dictionary (modified in-place).
    
    Side Effects:
        - Modifies the stages dict to auto-enable stages if dependencies are missing.
        - Logs warnings for each auto-enable action.
    """
    # Cache commonly needed paths to avoid repeated lookups
    profiles_path = Path(_p(cfg, "user_profiles"))
    summary_path  = Path(_p(cfg, "segment_summary"))
    fmap_path     = Path(_p(cfg, "feature_map"))

    # Dependency: segment needs user_profiles.csv
    if stages.get("segment") and not stages.get("ingest") and not profiles_path.exists():
        logger.warning(
            "'segment' is enabled but user_profiles.csv not found and 'ingest' is disabled. "
            "Auto-enabling 'ingest'."
        )
        stages["ingest"] = True

    # Dependency: goals needs segment_summary.csv + feature_goal_map.json
    if stages.get("goals") and not stages.get("segment") and not summary_path.exists():
        logger.warning(
            "'goals' is enabled but segment_summary.csv not found and 'segment' is disabled. "
            "Auto-enabling 'segment'."
        )
        stages["segment"] = True
        # segment itself needs profiles, so ensure ingest is also enabled
        if not profiles_path.exists() and not stages.get("ingest"):
            logger.warning("Auto-enabling 'ingest' (needed by 'segment').")
            stages["ingest"] = True

    # Dependency: goals also needs feature_goal_map.json from kb
    if stages.get("goals") and not stages.get("kb") and not fmap_path.exists():
        logger.warning(
            "'goals' is enabled but feature_goal_map.json not found and 'kb' is disabled. "
            "Auto-enabling 'kb'."
        )
        stages["kb"] = True

    # Cache additional paths for theme and template dependencies
    segments_path = Path(_p(cfg, "user_segments"))
    goals_path    = Path(_p(cfg, "segment_goals"))
    themes_path   = Path(_p(cfg, "communication_themes"))

    # Dependency: theme needs user_segments.csv
    if stages.get("theme") and not stages.get("segment") and not segments_path.exists():
        logger.warning(
            "'theme' needs user_segments.csv — auto-enabling 'segment'."
        )
        stages["segment"] = True
        if not profiles_path.exists() and not stages.get("ingest"):
            logger.warning("Auto-enabling 'ingest' (needed by 'segment').")
            stages["ingest"] = True

    # Dependency: template needs segment_goals.csv, communication_themes.csv, and kb outputs
    if stages.get("template"):
        if not stages.get("goals") and not goals_path.exists():
            logger.warning(
                "'template' needs segment_goals.csv — auto-enabling 'goals'."
            )
            stages["goals"] = True
        if not stages.get("theme") and not themes_path.exists():
            logger.warning(
                "'template' needs communication_themes.csv — auto-enabling 'theme'."
            )
            stages["theme"] = True
        if not stages.get("kb") and not fmap_path.exists():
            logger.warning(
                "'template' needs feature_goal_map.json — auto-enabling 'kb'."
            )
            stages["kb"] = True
        tone_path = Path(_p(cfg, "tone_matrix"))
        if not stages.get("kb") and not tone_path.exists():
            logger.warning(
                "'template' needs allowed_tone_hook_matrix.json — auto-enabling 'kb'."
            )
            stages["kb"] = True

    # Dependency: timing needs segment_summary.csv + user_segments.csv
    if stages.get("timing") and not stages.get("segment"):
        if not summary_path.exists() or not segments_path.exists():
            logger.warning(
                "'timing' needs segment data — auto-enabling 'segment'."
            )
            stages["segment"] = True
            if not profiles_path.exists() and not stages.get("ingest"):
                logger.warning("Auto-enabling 'ingest' (needed by 'segment').")
                stages["ingest"] = True

    # Dependency: schedule needs user_segments.csv, timing_recommendations.csv, message_templates.csv
    if stages.get("schedule"):
        templates_path = Path(_p(cfg, "message_templates"))
        timing_path    = Path(_p(cfg, "timing_recommendations"))
        if not stages.get("template") and not templates_path.exists():
            logger.warning(
                "'schedule' needs message_templates.csv — auto-enabling 'template'."
            )
            stages["template"] = True
        if not stages.get("timing") and not timing_path.exists():
            logger.warning(
                "'schedule' needs timing_recommendations.csv — auto-enabling 'timing'."
            )
            stages["timing"] = True
        if not stages.get("segment") and not segments_path.exists():
            logger.warning(
                "'schedule' needs user_segments.csv — auto-enabling 'segment'."
            )
            stages["segment"] = True
            if not profiles_path.exists() and not stages.get("ingest"):
                logger.warning("Auto-enabling 'ingest' (needed by 'segment').")
                stages["ingest"] = True

    # Dependency: learn (self-learning loop) needs all Iteration 0 outputs + experiment_results.csv
    if stages.get("learn"):
        exp_path       = Path(_p(cfg, "experiment_results"))
        templates_path = Path(_p(cfg, "message_templates"))
        timing_path    = Path(_p(cfg, "timing_recommendations"))
        if not exp_path.exists():
            logger.warning(
                "'learn' requires %s — create it before running the learn stage.",
                exp_path,
            )
        if not stages.get("schedule") and not Path(_p(cfg, "user_notification_schedule")).exists():
            logger.warning(
                "'learn' benefits from completed Iteration 0 schedule — "
                "consider running 'schedule' first."
            )
        if not stages.get("template") and not templates_path.exists():
            logger.warning(
                "'learn' needs message_templates.csv — auto-enabling 'template'."
            )
            stages["template"] = True
        if not stages.get("timing") and not timing_path.exists():
            logger.warning(
                "'learn' needs timing_recommendations.csv — auto-enabling 'timing'."
            )
            stages["timing"] = True


# ════════════════════════════════════════════════════════════════════════════════
# Stage Runner Functions
# ════════════════════════════════════════════════════════════════════════════════
# Each function calls the corresponding module's entry point with the appropriate
# configuration paths and parameters. These functions act as adapters between
# the pipeline orchestrator and the individual stage modules.

def run_ingest(cfg: dict) -> None:
    """
    Execute the user data ingestion stage.
    
    Validates raw user data, performs KNN imputation for missing values,
    engineers features (activeness, churn, propensity scores), and outputs
    a clean, enriched user profile dataset.
    """
    from user_data_ingestion import run_pipeline
    run_pipeline(
        input_path=_p(cfg, "raw_input"),
        output_path=_p(cfg, "user_profiles"),
    )


def run_kb(cfg: dict) -> None:
    """
    Execute the knowledge base ingestion stage.
    
    Parses knowledge_bank.md and generates three structured JSON files:
    - company_north_star.json: Core company values and objectives
    - allowed_tone_hook_matrix.json: Permissible tone/hook combinations per segment
    - feature_goal_map.json: Maps user features to business goals
    """
    from kb_ingestion import run_kb_ingestion
    run_kb_ingestion(
        kb_path=_p(cfg, "knowledge_bank"),
        output_dir=_p(cfg, "deliverables_dir"),
    )


def run_segment(cfg: dict) -> None:
    """
    Execute the user segmentation stage.
    
    Applies K-Means clustering (default k=8) to user profiles, generating:
    - user_segments.csv: User-to-segment assignments
    - segment_summary.csv: Aggregate statistics per segment
    - segmentation_plots.png: Visualization of clusters
    
    Also derives decision-tree rules for segment interpretation.
    """
    from segmentation import run_segmentation
    run_segmentation(
        input_path=_p(cfg, "user_profiles"),
        output_path=_p(cfg, "user_segments"),
        k=int(cfg.get("segmentation", {}).get("k", 8)),
        plots_path=_p(cfg, "segment_plots"),
        summary_path=_p(cfg, "segment_summary"),
    )


def run_goals(cfg: dict) -> None:
    """
    Execute the goal builder stage.
    
    Uses Gemini LLM to synthesize business goals for each segment, considering
    segment characteristics, north star values, and feature mappings.
    Outputs: segment_goals.csv with LLM-derived goals per segment.
    """
    from goal_builder import run_goal_builder
    run_goal_builder(
        feature_map_path=_p(cfg, "feature_map"),
        segments_path=_p(cfg, "segment_summary"),
        output_path=_p(cfg, "segment_goals"),
        enrich_map_path=_p(cfg, "feature_map"),   # enrich in-place
    )


def run_theme(cfg: dict) -> None:
    """
    Execute the theme engine stage.
    
    Assigns Octalysis-aligned engagement themes (e.g., Epic Meaning, Progress)
    to each segment based on their characteristics and goals.
    Outputs: communication_themes.csv with theme assignments.
    """
    from theme_engine import run_theme_engine
    run_theme_engine(
        segments_path=_p(cfg, "user_segments"),
        output_path=_p(cfg, "communication_themes"),
        tone_matrix_path=_p(cfg, "tone_matrix"),
    )


def run_template(cfg: dict) -> None:
    """
    Execute the template generator stage.
    
    Creates 5 bilingual (EN/HI) message variants per segment × time-unit × theme.
    Uses Gemini to generate personalized, tone-aligned templates respecting
    allowed tone/hook combinations from the knowledge base.
    Outputs: message_templates.csv with template variants.
    """
    from template_generator import run_template_generator
    run_template_generator(
        goals_path=_p(cfg, "segment_goals"),
        themes_path=_p(cfg, "communication_themes"),
        feature_map_path=_p(cfg, "feature_map"),
        tone_matrix_path=_p(cfg, "tone_matrix"),
        output_path=_p(cfg, "message_templates"),
    )


def run_timing(cfg: dict) -> None:
    """
    Execute the timing optimizer stage.
    
    Computes optimal notification delivery windows and expected click-through rates
    for each segment, balancing engagement patterns with frequency constraints.
    Outputs: timing_recommendations.csv with window allocations and CTR forecasts.
    """
    from timing_optimizer import run_timing_optimizer
    run_timing_optimizer(
        summary_path=_p(cfg, "segment_summary"),
        segments_path=_p(cfg, "user_segments"),
        output_path=_p(cfg, "timing_recommendations"),
    )


def run_schedule(cfg: dict) -> None:
    """
    Execute the schedule generator stage.
    
    Combines user segments, timing recommendations, and message templates
    to create individual-level notification schedules, respecting frequency caps
    and optimizing for overall engagement.
    Outputs: user_notification_schedule.csv with per-user notification plans.
    """
    from schedule_generator import run_schedule_generator
    run_schedule_generator(
        segments_path=_p(cfg, "user_segments"),
        timing_path=_p(cfg, "timing_recommendations"),
        templates_path=_p(cfg, "message_templates"),
        output_path=_p(cfg, "user_notification_schedule"),
    )


def run_learn(cfg: dict) -> None:
    """
    Execute the learning engine stage (Iteration 1: Self-Learning Loop).
    
    Reads experiment_results.csv (Iteration 0 performance feedback) and:
    - Preserves templates/timing for GOOD performers (no LLM calls)
    - Improves NEUTRAL templates using Gemini (with original as reference)
    - Redesigns BAD templates from scratch (suppresses original via UCB = -1)
    - Applies EMA timing updates (alpha=0.70)
    - Scores all templates using UCB1 multi-armed bandit (c=0.15)
    
    Outputs to iteration_1_after_learning/:
    - message_templates.csv (refined)
    - timing_recommendations.csv (updated)
    - ucb_scores.csv (bandit scores)
    - user_notification_schedule.csv (regenerated)
    - learning_delta_report.csv (performance deltas)
    """
    from learning_engine import run_learning_engine
    run_learning_engine(
        experiment_path=_p(cfg, "experiment_results"),
        templates_path=_p(cfg, "message_templates"),
        timing_path=_p(cfg, "timing_recommendations"),
        segments_path=_p(cfg, "user_segments"),
        goals_path=_p(cfg, "segment_goals"),
        themes_path=_p(cfg, "communication_themes"),
        feature_map_path=_p(cfg, "feature_map"),
        tone_matrix_path=_p(cfg, "tone_matrix"),
        out_dir=_p(cfg, "iteration_1_dir"),
    )


# ════════════════════════════════════════════════════════════════════════════════
# Stage Registry and Metadata
# ════════════════════════════════════════════════════════════════════════════════

# Maps stage name to its runner function for dynamic dispatch
STAGE_RUNNERS = {
    "ingest":   run_ingest,
    "kb":       run_kb,
    "segment":  run_segment,
    "goals":    run_goals,
    "theme":    run_theme,
    "template": run_template,
    "timing":   run_timing,
    "schedule": run_schedule,
    "learn":    run_learn,
}

# Display labels for each stage (used in console output)
STAGE_LABELS = {
    "ingest":   "USER INGESTION   →  codebase/pipeline_cache/user_profiles.csv",
    "kb":       "KB INGESTION     →  iteration_0_before_learning/ (3 JSONs)",
    "segment":  "SEGMENTATION     →  iteration_0_before_learning/user_segments.csv",
    "goals":    "GOAL BUILDER     →  iteration_0_before_learning/segment_goals.csv",
    "theme":    "THEME ENGINE     →  iteration_0_before_learning/communication_themes.csv",
    "template": "TEMPLATE GEN     →  iteration_0_before_learning/message_templates.csv",
    "timing":   "TIMING OPTIM.    →  iteration_0_before_learning/timing_recommendations.csv",
    "schedule": "SCHEDULE GEN     →  iteration_0_before_learning/user_notification_schedule.csv",
    "learn":    "LEARNING ENGINE  →  iteration_1_after_learning/ (4 outputs + schedule_v2)",
}


# ════════════════════════════════════════════════════════════════════════════════
# Console Output Formatting Functions
# ════════════════════════════════════════════════════════════════════════════════

# Banner width in characters for consistent alignment
W = 68


def _banner(cfg_path: str, stages: dict[str, bool]) -> None:
    """
    Print the opening banner showing pipeline configuration and enabled stages.
    
    Args:
        cfg_path (str): Path to the config file being used.
        stages (dict[str, bool]): Mapping of stage names to whether they are enabled.
    """
    enabled  = [s for s in STAGE_ORDER if stages.get(s)]
    disabled = [s for s in STAGE_ORDER if not stages.get(s)]
    ticks    = "  ".join(f"{s} ✓" for s in enabled)
    print("\n" + "═" * W)
    print("  PROJECT AURORA  –  Pipeline Runner")
    print(f"  Config : {cfg_path}")
    print(f"  Running: {ticks}")
    if disabled:
        print(f"  Skipped: {', '.join(disabled)}")
    print("═" * W)


def _stage_header(n: int, total: int, name: str) -> None:
    """
    Print a header before each stage execution.
    
    Args:
        n (int): Current stage number (1-indexed).
        total (int): Total number of stages to run.
        name (str): Stage name.
    """
    label = STAGE_LABELS.get(name, name.upper())
    print(f"\n{'─' * W}")
    print(f"  STAGE {n}/{total}: {label}")
    print("─" * W)


def _stage_done(name: str, elapsed: float) -> None:
    """
    Print a completion message after each stage finishes.
    
    Args:
        name (str): Stage name.
        elapsed (float): Elapsed time in seconds.
    """
    print(f"  ✓ Stage '{name}' complete in {elapsed:.1f}s")


def _final_banner(stages: dict[str, bool], cfg: dict, total_elapsed: float) -> None:
    """
    Print the final summary banner listing all deliverables and their locations.
    
    Organized into three categories:
    - Task 1 Deliverables: Core segmentation and goals
    - Task 2 Deliverables: Message personalization and scheduling
    - Task 3 Deliverables (if 'learn' ran): Iteration 1 refined outputs
    - Intermediate Outputs: Cache files used internally
    
    Args:
        stages (dict[str, bool]): Mapping of stage names to whether they ran.
        cfg (dict): Configuration dictionary.
        total_elapsed (float): Total pipeline runtime in seconds.
    """
    # Define which stages produce which deliverables
    DELIVERABLES = [
        ("kb",      "north_star",      "company_north_star.json"),
        ("kb",      "tone_matrix",     "allowed_tone_hook_matrix.json"),
        ("kb",      "feature_map",     "feature_goal_map.json"),
        ("segment", "user_segments",   "user_segments.csv"),
        ("goals",   "segment_goals",   "segment_goals.csv"),
    ]
    TASK2_DELIVERABLES = [
        ("theme",    "communication_themes",      "communication_themes.csv"),
        ("template", "message_templates",         "message_templates.csv"),
        ("timing",   "timing_recommendations",    "timing_recommendations.csv"),
        ("schedule", "user_notification_schedule","user_notification_schedule.csv"),
    ]
    TASK3_DELIVERABLES = [
        ("learn", "message_templates",          "message_templates.csv"),
        ("learn", "timing_recommendations",     "timing_recommendations.csv"),
        ("learn", "ucb_scores",                    "ucb_scores.csv"),
        ("learn", "user_notification_schedule", "user_notification_schedule.csv"),
        ("learn", "user_segments_v2",              "user_segments.csv"),
        ("learn", "learning_delta_report",         "learning_delta_report.csv"),
    ]
    INTERMEDIATES = [
        ("ingest",  "user_profiles",   "user_profiles.csv"),
        ("segment", "segment_summary", "segment_summary.csv"),
        ("segment", "segment_plots",   "segmentation_plots.png"),
    ]

    def _print_group(items):
        """Helper to print a group of deliverables with existence check."""
        for stage, path_key, label in items:
            if stages.get(stage):
                path = _p(cfg, path_key)
                exists = "✓" if Path(path).exists() else "✗"
                print(f"    {exists}  {label:<40}  {path}")

    print("\n" + "═" * W)
    print(f"  PIPELINE COMPLETE  |  total: {total_elapsed:.1f}s")
    print()
    print(f"  {'─' * (W - 4)}  Task 1 Deliverables")
    _print_group(DELIVERABLES)
    print()
    print(f"  {'─' * (W - 4)}  Task 2 Deliverables")
    _print_group(TASK2_DELIVERABLES)
    if stages.get("learn"):
        print()
        print(f"  {'─' * (W - 4)}  Task 3 Deliverables (Iteration 1)")
        _print_group(TASK3_DELIVERABLES)
    print()
    print(f"  {'─' * (W - 4)}  Intermediate Outputs")
    _print_group(INTERMEDIATES)
    print("═" * W + "\n")


# ════════════════════════════════════════════════════════════════════════════════
# Main Pipeline Execution Function
# ════════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Main entry point for the pipeline runner.
    
    1. Parses command-line arguments
    2. Resolves config path relative to project root
    3. Loads and validates configuration
    4. Determines which stages to run (with dependency checking)
    5. Executes stages in order with timing and error handling
    6. Prints final summary banner
    
    Flow:
        Parse CLI args → Load config → Resolve stages → Check dependencies
        → For each active stage: Run → Time → Report
        → Print final summary
    """
    args = _parse_args()

    # Resolve config path relative to project root (one level up from codebase/)
    script_dir  = Path(__file__).parent           # codebase/
    project_root = script_dir.parent              # project root
    config_path  = (project_root / args.config).resolve()

    # Change working directory to project root so all relative paths in config work
    import os
    os.chdir(project_root)

    cfg = load_config(str(config_path))

    # Validate segmentation k parameter
    k = int(cfg.get("segmentation", {}).get("k", 8))
    if not (6 <= k <= 12):
        print(f"ERROR: segmentation.k in config must be 6-12, got {k}")
        sys.exit(1)

    # Parse CLI overrides for stage selection
    cli_stages = [s.strip() for s in args.stages.split(",")] if args.stages else None
    cli_skip   = [s.strip() for s in args.skip.split(",")]   if args.skip   else None

    # Validate that specified stage names are valid
    for name_list, flag in [(cli_stages, "--stages"), (cli_skip, "--skip")]:
        if name_list:
            invalid = [s for s in name_list if s not in STAGE_ORDER]
            if invalid:
                print(f"ERROR: Unknown stage(s) in {flag}: {invalid}")
                print(f"       Valid stages: {', '.join(STAGE_ORDER)}")
                sys.exit(1)

    # Resolve which stages to run and check dependencies
    stages = resolve_stages(cfg, cli_stages, cli_skip)
    _check_dependencies(cfg, stages)

    # Get list of active stages in canonical order
    active_stages = [s for s in STAGE_ORDER if stages[s]]
    if not active_stages:
        print("No stages enabled. Check config.yaml stages: section or --stages flag.")
        sys.exit(0)

    # Print opening banner
    _banner(str(config_path), stages)

    # Execute stages with timing and error handling
    total_start = time.time()
    total_count = len(active_stages)

    for i, stage in enumerate(active_stages, 1):
        _stage_header(i, total_count, stage)
        t0 = time.time()
        try:
            # Call the stage runner function
            STAGE_RUNNERS[stage](cfg)
        except Exception as e:
            print(f"\n  ✗ Stage '{stage}' FAILED: {e}")
            logger.exception("Stage '%s' raised an exception", stage)
            sys.exit(1)
        _stage_done(stage, time.time() - t0)

    # Print final summary with all deliverables
    _final_banner(stages, cfg, time.time() - total_start)


# ════════════════════════════════════════════════════════════════════════════════
# Command-Line Argument Parsing
# ════════════════════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    """
    Parse and return command-line arguments.
    
    Supports:
    - --config / -c: Path to config YAML (relative to project root)
    - --stages: Comma-separated list of stages to run (overrides yaml)
    - --skip: Comma-separated list of stages to skip (applied on top of yaml)
    
    Returns:
        argparse.Namespace: Parsed arguments object.
    """
    p = argparse.ArgumentParser(
        description="Project Aurora – single-command pipeline runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python codebase/pipeline.py                          # run all enabled stages
  python codebase/pipeline.py --stages ingest,segment  # run only these stages
  python codebase/pipeline.py --skip kb,goals          # skip these stages
  python codebase/pipeline.py --config alt_config.yaml # use a different config
        """,
    )
    p.add_argument(
        "--config", "-c",
        default="codebase/config.yaml",
        help="Path to config YAML (relative to project root, default: codebase/config.yaml)",
    )
    p.add_argument(
        "--stages",
        default=None,
        metavar="STAGES",
        help="Comma-separated list of stages to run, e.g. 'ingest,segment' "
             "(overrides yaml stages: toggles). "
             f"Valid: {', '.join(STAGE_ORDER)}",
    )
    p.add_argument(
        "--skip",
        default=None,
        metavar="STAGES",
        help="Comma-separated list of stages to skip, e.g. 'kb,goals'. "
             "Applied on top of yaml stage toggles.",
    )
    return p.parse_args()


# ════════════════════════════════════════════════════════════════════════════════
# Script Entry Point
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
