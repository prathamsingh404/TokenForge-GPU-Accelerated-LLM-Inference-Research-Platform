"""Describe recorded experiment settings and identify comparisons still needed."""

from typing import Optional

from rich.console import Console
from rich.table import Table
from rich.text import Text

from core.database import ExperimentDB


def run_analysis(experiment_id: Optional[str] = None, model_name: Optional[str] = None):
    console = Console()
    if experiment_id is None and model_name:
        console.print(f"Model {model_name}: provide a recorded experiment to analyze measurements.", markup=False)
        return
    with ExperimentDB() as db:
        if experiment_id is None:
            latest = db.list_experiments(limit=1)
            if not latest:
                console.print("No experiments have been recorded yet.")
                return
            experiment_id = latest[0]["id"]
        experiment = db.get_experiment(experiment_id)
        if experiment is None:
            raise ValueError(f"Unknown experiment {experiment_id}")
        measurements = db.get_metrics(experiment_id)

    console.print(f"{experiment['name']} | {experiment['model_name']} | {experiment['phase']}", markup=False)
    if measurements:
        table = Table("Recorded metric", "Value", "Unit")
        for measurement in measurements:
            table.add_row(Text(measurement["metric_name"]), str(measurement["metric_value"]), Text(measurement["unit"] or ""))
        console.print(table)
    else:
        console.print("This experiment has no recorded metrics.")
    if experiment["phase"] == "scheduler_simulation":
        console.print("Virtual-time outcomes depend on the service-time assumption.")
        return
    if experiment.get("batch_size") == 1:
        console.print("To test a batching effect, repeat the same prompt, output length and precision at a larger batch size.")
    if experiment.get("quantization") in {"fp32", "fp16", "bf16"}:
        console.print("To test quantization, compare peak memory, generated-token quality and runtime on the same inputs.")
