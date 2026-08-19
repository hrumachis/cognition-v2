from substrate.binary_vm import Instruction, Opcode, decode_program, encode_program
from substrate.connections import Connection, harmonic_project, harmonic_ratio
from substrate.module import ActivationContext, Module, PlasticityContext
from substrate.plasticity import LocalPlasticity, PlasticityConfig
from substrate.program_module import ProgramModule
from substrate.sphere import NeuralSphere

__all__ = [
    "ActivationContext",
    "Connection",
    "Instruction",
    "LocalPlasticity",
    "Module",
    "NeuralSphere",
    "Opcode",
    "PlasticityConfig",
    "PlasticityContext",
    "ProgramModule",
    "decode_program",
    "encode_program",
    "harmonic_project",
    "harmonic_ratio",
]
