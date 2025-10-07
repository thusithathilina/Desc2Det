import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import logging
from io import StringIO
from abc import ABC, abstractmethod
from ..manager import SdlManager
from ..mobiflow import UE_MOBIFLOW_NS, BS_MOBIFLOW_NS, UEMobiFlow, BSMobiFlow
from .formatter import LogFormatter


class DLAgent(ABC):

    def __init__(self):
        # create console handler with a higher log level
        self.logger = logging.getLogger("llmbd")
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False  # avoid double printing
        ch = logging.StreamHandler()
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(LogFormatter())
        self.logger.addHandler(ch)
        # latest mobiflow index read from the database
        self.ue_mobiflow_idx = 0
        self.bs_mobiflow_idx = 0
        self.bs_mobiflow = {}
        self.ue_mobiflow = {}

    def load_mobiflow(self, sdl_mgr: SdlManager) -> dict:
        """
        Load all mobiflow entries from the SDL database

        Parameters:
            sdl_mgr: SDL Manager instance
        """
        start_ue_mf_idx = self.ue_mobiflow_idx
        start_bs_mf_idx = self.bs_mobiflow_idx
        while True:
            resp = sdl_mgr.get_sdl_with_key(UE_MOBIFLOW_NS, self.ue_mobiflow_idx)
            if resp is None or len(resp) == 0:
                break
            else:
                mf_data = resp[str(self.ue_mobiflow_idx)]
                self.ue_mobiflow[self.ue_mobiflow_idx] = mf_data[2:].decode("ascii")  # remove first two non-ascii chars
                self.ue_mobiflow_idx += 1

        while True:
            resp = sdl_mgr.get_sdl_with_key(BS_MOBIFLOW_NS, self.bs_mobiflow_idx)
            if resp is None or len(resp) == 0:
                break
            else:
                mf_data = resp[str(self.bs_mobiflow_idx)]
                self.bs_mobiflow[self.bs_mobiflow_idx] = mf_data[2:].decode("ascii")  # remove first two non-ascii chars
                self.bs_mobiflow_idx += 1
        
        # only return the mobiflow loaded in this query
        if self.ue_mobiflow_idx != 0:
            ret_ue_mf = {key: self.ue_mobiflow[key] for key in range(start_ue_mf_idx, self.ue_mobiflow_idx)}
        else:
            ret_ue_mf = {}
        
        if self.bs_mobiflow_idx != 0:
            ret_bs_mf = {key: self.bs_mobiflow[key] for key in range(start_bs_mf_idx, self.bs_mobiflow_idx)}
        else:
            ret_bs_mf = {}

        return ret_ue_mf, ret_bs_mf 

    @abstractmethod
    def encode(self, raw_data):
        pass

    @abstractmethod
    def predict(self, input_data):
        pass


class LLMAgent(DLAgent):
    def __init__(self, sequence_length=1):
        super().__init__()
        self.rat = "5G"
        self.sequence_length = sequence_length
        logging.info(f"LLM based Detection Agent initialized with sequence length: {self.sequence_length}")

    def encode(self, raw_data):
        pass

    def predict(self, input_data):
        pass
