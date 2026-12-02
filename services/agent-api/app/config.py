import os 
from dotenv import load_dotenv

basedir = os.path.abspath(os.path.dirname(__file__))
dotenv_path = os.path.join(basedir, '../../../.env')
load_dotenv(dotenv_path)

class Config:
    LITELLM_MASTER_KEY= os.environ.get('LITELLM_MASTER_KEY')
    LITELLM_BASE_URL= os.environ.get('LITELLM_BASE_URL', 'http://localhost:4000').rstrip('/')
    LITELLM_MODEL= os.environ.get('LITELLM_MODEL', 'local-small')