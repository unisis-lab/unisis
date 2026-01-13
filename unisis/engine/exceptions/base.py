"""
Exception Base Class

Defines base class for all Unisis exceptions.
"""


class UnisisError(Exception):
    """
    Unisis Exception Base Class
    
    All Unisis-related exceptions should inherit from this class.
    """
    
    def __init__(self, message: str, details: dict = None):
        """
        Initialize exception
        
        Args:
            message: Error message
            details: Additional error details (optional)
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}
    
    def __str__(self) -> str:
        """Return string representation of exception"""
        if self.details:
            details_str = ', '.join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({details_str})"
        return self.message

