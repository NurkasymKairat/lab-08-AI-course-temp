"""The one exception the command line turns into a short message."""


class ShoplearnError(Exception):
    """A problem the user can fix (bad file, bad argument); printed without a traceback."""
