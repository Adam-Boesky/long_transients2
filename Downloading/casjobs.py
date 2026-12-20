"""The MAST CasJobs client (PanSTARRS_DR2 context). One account, so only one process should talk to CasJobs at a time."""
from mastcasjobs import MastCasJobs

from Extracting.utils import get_credentials

MAST_CREDENTIAL_FNAME = 'mast_dino_login.txt'
wsid, password = get_credentials(MAST_CREDENTIAL_FNAME)
MASTCASJOBS = MastCasJobs(context="PanSTARRS_DR2", userid=wsid, password=password, request_type='POST')
