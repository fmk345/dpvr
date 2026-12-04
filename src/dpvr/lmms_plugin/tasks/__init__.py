"""Empty tasks subpackage, present only to satisfy the plugin convention of lmms-eval 0.5.0.

``lmms_eval/__main__.py`` unconditionally runs, for every name in ``LMMS_EVAL_PLUGINS``,

    importlib.util.find_spec(f"{plugin}.tasks").submodule_search_locations[0]

and ``scripts/revision/eval_lmms.py`` always appends ``dpvr.lmms_plugin``. This plugin only
registers models (``models/``). Without a ``tasks`` subpackage, ``find_spec`` returns
``None`` and indexing ``[0]`` raises ``AttributeError``, so every evaluation would fail at
start-up.

With this file the name resolves. The directory stays empty: lmms-eval appends the path to
``args.include_path`` only after its ``TaskManager`` has been built and nothing reads it
afterwards, so nothing placed here is scanned. Add modules here only if custom tasks are
ever needed.
"""
