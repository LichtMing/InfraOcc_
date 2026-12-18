"""Imported only by V9 experiment configurations after the author bootstrap."""
from .v9_dataset import register as register_train
from .v9_eval import register as register_eval

register_train()
register_eval()
