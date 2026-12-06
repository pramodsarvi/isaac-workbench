"""VLM success checker: after a pick, ask whether the named cube is lifted in the gripper. Only an explicit leading "yes" counts;
anything else (including garbage or a refusal) is a failed check, so ambiguity never counts as success."""
import re

PROMPT = "CHECK {colour} cube. Is the {colour} cube currently held in the robot's gripper, lifted off the table? Answer yes or no."


def verify(vlm, image, colour):
    return re.match(r"\s*yes\b", vlm.ask(image, PROMPT.format(colour=colour)).lower()) is not None
