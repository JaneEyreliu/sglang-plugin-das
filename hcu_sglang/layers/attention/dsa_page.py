def physical_page_size(page_size: int, index_kpool: int) -> int:
    if index_kpool < 1 or 64 % index_kpool or page_size != 64 * index_kpool:
        raise ValueError(
            f"HCU DSA requires page_size=64 * index_kpool, got "
            f"page_size={page_size}, index_kpool={index_kpool}"
        )
    return page_size // index_kpool
