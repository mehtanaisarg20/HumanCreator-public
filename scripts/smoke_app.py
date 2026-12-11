from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from human_creator.server import app
from human_creator.config import APP_ROOT

assert APP_ROOT == root
assert len(app.routes) > 0
print('Application imports:', APP_ROOT, 'routes:', len(app.routes))
