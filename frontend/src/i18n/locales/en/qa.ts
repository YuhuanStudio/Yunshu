import type zh from "../zh-TW/qa.ts";
import type { Shape } from "../../types.ts";

const qa: Shape<typeof zh> = {
  title: "Verification",
  description:
    "Recent results of the verification system: each run's verdict, the cells that failed and coverage.",
  running: "Running",
  error: "Could not read the verification results",
  loading: "Loading…",
  seconds: "{n} s",
  unsupportedTitle: "Verification results are not configured",
  unsupportedDescription:
    "Set YUNSHU_VERIFY_RESULTS to the result directory and this page shows recent runs and coverage.",
  "status.PASS": "Pass",
  "status.FAIL": "Fail",
  "status.INFRA": "Infrastructure",
  "status.INCONCLUSIVE": "Inconclusive",
  "status.NOT_RUN": "Not run",
  "status.N/A": "Not applicable",
  "status.EXCLUDED": "Excluded",
  "stat.latest": "Latest run",
  "stat.runs": "Runs",
  "stat.coverage": "Coverage (green)",
  "stat.items": "{count} items",
  "stat.wall": "Latest wall time",
  "runs.title": "Runs",
  "runs.description": "Select a row to see its failing cells.",
  "runs.none": "No runs recorded yet.",
  "runs.run": "Commit",
  "runs.tier": "Tier",
  "runs.device": "Device",
  "runs.verdict": "Verdict",
  "runs.cellsHead": "Cells",
  "runs.started": "Started",
  "runs.cells": "{green} of {total} green",
  "cells.title": "Cells of run {run}",
  "cells.description": "Only cells that are not green, with the reason.",
  "cells.allGreen":
    "All {count, plural, one {# cell is} other {# cells are}} green.",
  "coverage.title": "Coverage",
  "coverage.description":
    "Latest known result per source kind (from the last {runs, plural, one {# run} other {# runs}}).",
  "coverage.kind": "Kind",
  "coverage.items": "Items",
  "coverage.green": "Green",
  "coverage.worst": "Worst status",
  "trends.title": "Trends",
  "trends.description": "Measured values over the most recent runs; the change compares the newest value with the one before it.",
  "trends.metric": "Cell / metric",
  "trends.model": "Model",
  "trends.latest": "Latest",
  "trends.change": "Change",
  "trends.runs": "Runs",
};

export default qa;
