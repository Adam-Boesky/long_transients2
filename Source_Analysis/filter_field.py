"""Moved to `Filtering/` (filter_field.py, filters.py, envelope.py, forced.py, report.py). This module re-exports
every name so existing notebooks and scripts keep working; new code should import from `Filtering`."""
from Extracting import ps1_skycells, ps1_stack                   # noqa: F401
from Extracting.utils import get_data_path                       # noqa: F401
from Filtering import envelope, filters, forced, report          # noqa: F401
from Filtering import filter_field as _run

for _m in (filters, envelope, forced, report, _run):             # every name, the underscored helpers included
    globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})
del _m

if __name__ == '__main__':
    import runpy
    runpy.run_module('Filtering.filter_field', run_name='__main__')
