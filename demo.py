from SOC.logger import logging
from SOC.exception import SocException
import sys


logging.info("welcom to our custom log")

try:
    a = 1/0
except Exception as e:
    raise SocException(e, sys)