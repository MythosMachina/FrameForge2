from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrainConfig:
    run_id: str
    total_steps: Optional[int] = None
    total_epochs: Optional[int] = None
    state_path: Optional[str] = None
    sample_prompts: List[str] = field(default_factory=list)
