class ApiError(Exception):
    """An error with an HTTP status and a message the frontend shows to the user.

    main.py turns it into {"detail": message}, the shape script.js already reads.
    """

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
