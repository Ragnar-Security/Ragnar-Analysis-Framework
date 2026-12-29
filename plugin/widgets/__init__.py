"""Binary Ninja UI renderers.

The replay sidebar is registered only in the UI process. Taint and similarity
commands log complete results; their Qt table constructors remain available
for callers that explicitly host a widget. Importing this package requires no Qt.
"""
