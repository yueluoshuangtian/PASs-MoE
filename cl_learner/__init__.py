from .base import BaseCLearner
from .ewc import EWCLearner
from .lwf import LwFLearner
from .mas import MASLearner
from .OLoRA import OLoRALearner
from .tir import TIREWCLearner, TIRMASLearner
from .task_encoder import TaskEncoder
from .eproj import EprojLearner
from .der import DERLearner
from .LoTA import LoTALearner
from .ewclora import EWCLoraLearner
from .moelora import moeloraLearner
from .L2P import L2PLearner
__ALL__ = ['BaseCLearner',
           'EWCLearner',
           'LwFLearner',
           'MASLearner',
           'OLoRALearner',
            'DERLearner',
           'TIREWCLearner',
           'TIRMASLearner',
           'EprojLearner',
           'TaskEncoder',
           'LoTALearner',
           'moeloraLearner',
           'L2PLearner',
           'EWCLoraLearner']
