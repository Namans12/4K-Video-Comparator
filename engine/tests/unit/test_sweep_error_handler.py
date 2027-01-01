from error_handler import (
    ErrorCategory, ErrorCode, ErrorHandler, VideoComparatorError,
)


def test_suppressed_category_is_not_recorded():
    handler = ErrorHandler()
    handler.clear()
    try:
        handler.suppress_category(ErrorCategory.GPU)
        handler.record_error(VideoComparatorError(ErrorCode.CUDA_ERROR))
        handler.record_error(VideoComparatorError(ErrorCode.FILE_NOT_FOUND))
        assert [e.error_code for e in handler.get_errors()] == [ErrorCode.FILE_NOT_FOUND]
        handler.unsuppress_category(ErrorCategory.GPU)
        handler.record_error(VideoComparatorError(ErrorCode.CUDA_ERROR))
        assert handler.has_errors(ErrorCategory.GPU)
    finally:
        handler.clear()
