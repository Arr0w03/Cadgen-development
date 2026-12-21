import sys
import dataclasses
import inspect

# Python 3.14.x compatibility fix for dataclasses with slots=True and init=False (used by networkx)
if sys.version_info >= (3, 14):
    try:
        src = inspect.getsource(dataclasses._add_slots)
        if "init_annotate = newcls.__init__.__annotate__" in src:
            fixed_src = src.replace(
                "init_annotate = newcls.__init__.__annotate__",
                "init_annotate = getattr(newcls.__init__, '__annotate__', None)"
            )
            exec(fixed_src, dataclasses.__dict__)
    except Exception:
        pass
