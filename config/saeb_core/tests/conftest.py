import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                                        # config/saeb_core
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'ekarus'))  # ekarus_setup: reference products
