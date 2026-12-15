"""ACE Flash Token Lab: experimental research nodes for ACE Music V1 Flash.

Provides factored multi-stream music-token guidance (Score Adherence + Anti-Generic
Contrastive Style with APC + Time-Varying Timeline), musical token sampling
(Min-P, Entropy-Adaptive Temperature, Motif-Safe/Additive Repetition), Music Token
Studio (save/load/recondition/prefix-continue), and Creative ABC Arranger.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
