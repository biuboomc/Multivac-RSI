"""Against the unpatched loop_structure: is a loop that consumes what it has not gathered accepted?"""
import sys
sys.path.insert(0, "src")
from rsiplat.loop_structure import (LoopStructure, Operation, Position,
                                    RSIHUB_STAGE_POSITIONS, stage_position)

broken = LoopStructure(operations={
    Position.OBSERVE: (Operation(name="analyze", plugin="p", inputs=("rollout",)),),
    Position.EXPERIMENT: (Operation(name="rollout", plugin="p", outputs=("rollout",)),)})
order = [(s.position.value, s.index, s.operation) for s in broken.steps(1)]
print("accepted:", order)
print("VERDICT:", "ACCEPTED SILENTLY -- analyze runs %d steps before rollout"
      % (order.index(("experiment", 0, "rollout")) - order.index(("observe", 0, "analyze"))))
print("table says rollout ->", stage_position("rollout").value,
      "| validate ->", stage_position("validate").value,
      "| reflect ->", stage_position("reflect").value)
print("positions covered:", sorted({p.value for p in RSIHUB_STAGE_POSITIONS.values()}))
print("has free_positions:", hasattr(LoopStructure, "free_positions"))
print("has unproduced_inputs:", hasattr(LoopStructure, "unproduced_inputs"))
