# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Lê Thị Phương
**Nhóm:** Nhóm 11-E402
**Ngày:** 10/4/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**

High cosine similarity (giá trị gần tiến tới 1) nghĩa là hai vector chỉ về cùng một hướng trong không gian đa chiều, cho thấy hai văn bản có sự tương đồng lớn về ngữ nghĩa hoặc nội dung.

**Ví dụ HIGH similarity:**
- Sentence A: "Hôm nay trời nắng rực rỡ và rất nóng."
- Sentence B: "Thời tiết hôm nay có nắng gắt và nhiệt độ cao."
- Tại sao tương đồng: Cả hai câu đều sử dụng các từ đồng nghĩa (nắng gắt - nắng rực rỡ, nóng - nhiệt độ cao) để mô tả cùng một trạng thái thời tiết.

**Ví dụ LOW similarity:**
- Sentence A: "Tôi thích ăn phở"
- Sentence B: "Hôm nay trời đẹp."
- Tại sao khác: Hai câu thuộc 2 chủ đề hoàn toàn khác biệt, không có từ ngữ hay ngữ cảnh chung.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**

Vì cosine similarity tập trung vào hướng của vector thay vì độ dài. Trong NLP, hai văn bản có độ dài khác nhau (một đoạn văn ngắn vs một trang giấy) nhưng cùng chủ đề sẽ có hướng tương tự nhau, trong khi Euclidean distance sẽ coi chúng là rất khác biệt vì khoảng cách giữa các điểm mút vector rất xa.
### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* 
num_chunks = ceil((doc_length - overlap) / (chunk_size - overlap))

Step_size = 500 - 50 = 450

Số chunk = (10000-50)/450 = 22.11 -> 23 chunks

> *Đáp án:* 23 chunks

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> Overlap tăng -> step size giảm -> số chunks tăng.
> Chúng ta muốn overlap nhiều hơn để đảm bảo ngữ cảnh ở cuối chunk này không bị cắt đứt đột ngột mà được nối tiếp sang chunk sau, giúp mô hình embedding hiểu được mối liên hệ giữa các phần của văn bản.
---

## 2. Document Selection — Nhóm (10 điểm)

**Domain:** Quản trị và Quy chế Đại học (VinUniversity)

**Tại sao nhóm chọn domain này?**

> Lý do:
    - Tài liệu có cấu trúc phân cấp (Chương, Điều, Khoản) rõ ràng, giúp kiểm thử khả năng giữ ngữ cảnh của các thuật toán chunking.
    - Nội dung mang tính pháp lý, đòi hỏi độ chính xác cao trong retrieval.
    - Phù hợp để xây dựng hệ thống RAG thực tế hỗ trợ sinh viên tra cứu thông tin nhanh chóng.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | Quy-che-to-chuc-va-hoat-dong-truong-dai-hoc.txt | Nội bộ VinUni | ~73,000 | category=regulation, source=vinuni |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `source` | string | `vinuni` | Truy vết nguồn tài liệu chính |
| `category` | string | `regulation` | Phân loại loại hình tài liệu |
| `language` | string | `vi` | Đánh dấu ngôn ngữ của tài liệu |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| Quy-che-to-chuc... | FixedSizeChunker (`fixed_size`) | 120 | 497.9 | **Không** (Cắt ngang Điều/Khoản) |
| Quy-che-to-chuc... | SentenceChunker (`by_sentences`) | 137 | 389.3 | **Trung bình** (Giữ được câu văn) |
| Quy-che-to-chuc... | RecursiveChunker (`recursive`) | 128| 419.1 | **Tốt** (Giữ được cấu trúc Khoản/Điểm) |
| Quy-che-to-chuc... | RecursiveChunker (`recursive`) | 65| 895.9 | **Rất tốt** (Giữ trọn vẹn Điều khoản) |

### Strategy Của Tôi

**Loại:** `LegalChunker` (Custom Strategy)

**Mô tả cách hoạt động:**

Hệ thống chunking được thiết kế dựa trên cấu trúc phân cấp của văn bản pháp luật tiếng Việt (Chương -> Điều -> Khoản -> Điểm), thay vì chia theo độ dài cố định. Văn bản trước hết được tách theo Chương; nếu một Chương ngắn hơn ngưỡng max_chars thì được giữ nguyên, ngược lại sẽ tiếp tục chia theo Điều. Ở cấp Điều, hệ thống áp dụng chiến lược gộp động: các Điều ngắn sẽ được gộp lại miễn là tổng độ dài không vượt quá ngưỡng, nhằm tăng lượng ngữ cảnh trong mỗi chunk. Ngược lại, nếu một Điều quá dài vượt ngưỡng, hệ thống sẽ không gộp mà chia nhỏ theo Khoản; nếu vẫn còn dài, sẽ tiếp tục chia thô theo dòng. Ngoài ra, mỗi chunk được bổ sung tiêu đề Chương hoặc Điều nếu thiếu, nhằm đảm bảo tính độc lập về ngữ nghĩa. Cách tiếp cận này giúp cân bằng giữa việc giữ cấu trúc pháp lý và tối ưu hiệu quả truy xuất trong hệ thống RAG.

**Tại sao tôi chọn strategy này cho domain nhóm?**

Chiến lược chunking này được lựa chọn vì phù hợp với đặc thù của văn bản pháp luật, vốn có cấu trúc phân cấp rõ ràng (Chương → Điều → Khoản → Điểm) và yêu cầu cao về tính chính xác ngữ nghĩa. Nếu sử dụng phương pháp chia đoạn theo độ dài cố định, nội dung có thể bị cắt giữa các Điều hoặc Khoản, dẫn đến mất ngữ cảnh và làm giảm hiệu quả truy xuất. Do đó, việc khai thác cấu trúc sẵn có giúp giữ nguyên ý nghĩa pháp lý của từng đoạn. Bên cạnh đó, cơ chế gộp các Điều ngắn và tách các Điều dài cho phép cân bằng giữa độ dài và mật độ thông tin của mỗi chunk, từ đó cải thiện chất lượng embedding và tăng độ chính xác khi truy vấn trong hệ thống RAG.
**Code snippet (nếu custom):**
```python
# Paste implementation here
class LegalChunker:
    """
    Hệ thống xử lý văn bản pháp lý tiếng Việt.
    Nguyên tắc: Chương -> Điều -> Khoản -> Điểm.
    Tính năng: Tự động gộp các Điều ngắn và chia nhỏ các Điều dài.
    """

    PATTERNS = {
        "chapter": r'(?:Chương|CHƯƠNG)\s+[IVXLCDM]+[:.\s-]*.*\n',
        "article": r'Điều\s+\d+[:.\s-]*.*\n',
        "clause": r'\n\d+\.(?!\d).*\n',
        "point": r'\n[đa-z]\).*\n'
    }

    def __init__(self, max_chars: int = 3000) -> None:
        self.max_chars = max_chars

    def __get_splits(self, text, pattern):
        chunks = []
        prev = 0
        headers = []
        for match in re.finditer(pattern, text):
            chunks.append(text[prev:match.start()])
            prev = match.start()
            headers.append(match.group(0).strip())
        if prev < len(text):
            chunks.append(text[prev:])
        return chunks, headers

    def chunk_to_json(self, raw_text: str, doc_id: str = "doc") -> list[dict]:
        final_output = []
        
        # 1. Chia theo Chương
        ch_chunks, ch_headers = self.__get_splits(raw_text, self.PATTERNS["chapter"])
        
        # Xử lý phần text mở đầu (nếu có)
        if ch_chunks[0].strip():
            final_output.extend(self._process_segment(ch_chunks[0], None, doc_id))

        # Xử lý từng Chương
        for i in range(1, len(ch_chunks)):
            header = ch_headers[i-1]
            content = ch_chunks[i]
            full_chapter_text = header + "\n" + content
            
            if len(full_chapter_text) <= self.max_chars:
                # Nếu Chương đủ ngắn -> 1 chunk
                final_output.append(self._create_chunk(
                    full_chapter_text, "chapter", header, 
                    self._extract_article_numbers(full_chapter_text), doc_id
                ))
            else:
                # Nếu Chương quá dài -> Chia theo Điều và Gộp
                final_output.extend(self._process_segment(content, header, doc_id))
                
        # Gán lại ID và Chunk Index
        for idx, item in enumerate(final_output):
            item["id"] = idx
            item["metadata"]["chunk_index"] = idx
            
        return final_output

    def _process_segment(self, text, chapter_header, doc_id):
        """Chia Điều và thực hiện Gộp các Điều ngắn"""
        art_chunks, art_headers = self.__get_splits(text, self.PATTERNS["article"])
        
        segments = []
        # Phần text trước Điều đầu tiên trong Chương
        if art_chunks[0].strip():
            # Treat intro text as a segment with no articles
            segments.append({"text": art_chunks[0], "articles": []})

        for i in range(1, len(art_chunks)):
            header = art_headers[i-1]
            content = art_chunks[i]
            art_num = self._extract_one_article_num(header)
            segments.append({"text": header + "\n" + content, "articles": [art_num]})

        # Tiến hành GỘP (Merge)
        merged_chunks = []
        current_text = ""
        current_articles = []
        
        for seg in segments:
            # Nếu bản thân một Điều đã quá dài -> Phải tách ngay, không gộp
            if len(seg["text"]) > self.max_chars:
                # Xả kho đang gộp trước đó
                if current_text:
                    merged_chunks.append(self._create_chunk_auto_level(current_text, chapter_header, current_articles, doc_id))
                    current_text = ""
                    current_articles = []
                
                # Chia nhỏ Điều dài này thành các Khoản
                merged_chunks.extend(self._split_into_clauses(seg["text"], chapter_header, seg["articles"][0] if seg["articles"] else "N/A", doc_id))
                continue

            # Thử gộp
            test_text = (current_text + "\n\n" + seg["text"] if current_text else seg["text"])
            if len(test_text) <= self.max_chars:
                current_text = test_text
                current_articles.extend(seg["articles"])
            else:
                # Vượt ngưỡng -> Đóng chunk hiện tại và bắt đầu chunk mới
                if current_text:
                    merged_chunks.append(self._create_chunk_auto_level(current_text, chapter_header, current_articles, doc_id))
                current_text = seg["text"]
                current_articles = seg["articles"]

        if current_text:
            merged_chunks.append(self._create_chunk_auto_level(current_text, chapter_header, current_articles, doc_id))
            
        return merged_chunks

    def _split_into_clauses(self, text, chapter_header, article_name, doc_id):
        """Chia một Điều quá dài thành các Khoản"""

        header_match = re.search(self.PATTERNS["article"], text)
        art_header = header_match.group(0).strip() if header_match else article_name

        clauses, _ = self.__get_splits(text, self.PATTERNS["clause"])
        
        results = []
        if len(clauses) <= 1:
            return self._hard_split(text, chapter_header, article_name, doc_id)

        for c in clauses:
            if not c.strip(): continue
            content = c.strip()
            if article_name not in content[:100]:
                content = (chapter_header + "\n" if chapter_header else "") + art_header + "\n" + content
            
            results.append(self._create_chunk(content, "clause", chapter_header, [article_name], doc_id))
        return results

    def _hard_split(self, text, chapter, article_name, doc_id):
        lines = text.split('\n')
        chunks = []
        curr = ""
        for l in lines:
            if not curr and not l.strip(): continue
            test = (curr + "\n" + l if curr else l)
            if len(test) < self.max_chars:
                curr = test
            else:
                if curr: chunks.append(self._create_chunk(curr, "clause", chapter, [article_name], doc_id))
                curr = l
        if curr: chunks.append(self._create_chunk(curr, "clause", chapter, [article_name], doc_id))
        return chunks

    def _create_chunk_auto_level(self, text, chapter, articles, doc_id):
        level = "mixed" if len(articles) > 1 else "article"
        # Bổ sung context Chương nếu chưa có
        final_text = text
        if chapter and chapter.split('\n')[0] not in text[:200]:
            final_text = chapter + "\n" + text
        return self._create_chunk(final_text, level, chapter, articles, doc_id)

    def _create_chunk(self, text, level, chapter, articles, doc_id):
        return {
            "id": 0,
            "text": text.strip(),
            "metadata": {
                "level": level,
                "chapter": chapter,
                "articles": articles,
                "source": doc_id,
                "chunk_index": 0,
                "char_len": len(text.strip())
            }
        }

    def _extract_article_numbers(self, text):
        return re.findall(r'Điều\s+\d+', text)

    def _extract_one_article_num(self, header):
        m = re.search(r'Điều\s+\d+', header)
        return m.group(0) if m else "N/A"

    def chunk(self, text: str) -> list[str]:
        res = self.chunk_to_json(text)
        return [r['text'] for r in res]

    def chunk_to_dicts(self, raw_text: str, doc_id: str = "doc") -> list[dict]:
        """Tương thích với các script yêu cầu chunk_to_dicts"""
        return self.chunk_to_json(raw_text, doc_id)

```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| Quy-che-to-chuc... | FixedSizeChunker (Baseline) | 120 | 497.9 | Thấp (Nhiều nhiễu) |
| Quy-che-to-chuc... | **LegalChunker** | 65 | 895.9 | **Cao nhất** (Chính xác 100% Điều khoản) |


### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| 2A202600107-Lê Thị Phương | `LegalChunker` | 9/10 | Giữ được cấu trúc và ngữ nghĩa văn bản pháp luật, Tạo chunk có độ dài hợp lý, giàu thông tin | Phụ thuộc vào định dạng và regex, Kém hiệu quả với văn bản không chuẩn |
| 2A202600369-Hồ Thị Tố Nhi | `StructuralLegalChunker` | 9/10 | Bảo toàn trọn vẹn ngữ cảnh của các Điều khoản, độ chính xác cao nhất cho domain Quy chế. | Có nhiều chunk hơn baseline; các Điều quá dài vẫn phải chia nhỏ qua fallback đệ quy. |


**Strategy nào tốt nhất cho domain này? Tại sao?**
> Chiến lược **LegalChunker** là tốt nhất cho domain Quy chế. Bởi vì văn bản quy phạm pháp luật được xây dựng trên đơn vị "Điều" (Article) như một khối ngữ nghĩa độc lập. Việc sử dụng Regex để tách theo Điều khoản giúp bảo toàn trọn vẹn ngữ cảnh của quy định, tránh việc bị cắt ngang ở giữa làm mất thông tin quan trọng. Kết quả Benchmark thực tế cho điểm số similarity cao nhất khi truy vấn đúng vào các Điều liên quan.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:

Tôi sử dụng re.split(r'(?<=[.!?])\s+', text.strip()). Logic này sử dụng look-behind để tìm dấu kết thúc câu (., !, ?) theo sau là khoảng trắng mà không xóa mất dấu câu đó. Sau đó, các câu được nhóm lại theo tham số max_sentences_per_chunk bằng cách duyệt qua list sentences với bước nhảy (step) tương ứng.

**`RecursiveChunker.chunk` / `_split`** — approach:

Thuật toán hoạt động theo nguyên tắc chia để trị (recursive split). Nó ưu tiên cắt văn bản theo các dấu phân tách có ý nghĩa lớn trước (đoạn văn \n\n, rồi đến xuống dòng \n). Nếu một khối sau khi cắt vẫn vượt quá chunk_size, hàm sẽ tự gọi lại chính nó (self._split) với bộ phân tách có ưu tiên thấp hơn (như dấu cách hoặc từng ký tự) cho đến khi đạt kích thước hợp lệ.

**`StructuralLegalChunker.chunk`** — approach:

Chia văn bản dựa trên cấu trúc phân cấp (Chương → Điều → Khoản), kết hợp chiến lược thích ứng: các đoạn ngắn được gộp lại để tăng ngữ cảnh, trong khi các đoạn dài được tách nhỏ theo cấp thấp hơn hoặc theo dòng. Đồng thời, hệ thống bổ sung tiêu đề Chương/Điều khi cần để đảm bảo mỗi chunk có ngữ nghĩa độc lập và phù hợp cho truy xuất.

### EmbeddingStore

**`add_documents` + `search`** — approach:

    - Lưu trữ: Mỗi tài liệu được chuyển thành một "record" gồm ID, content, metadata và vector embedding (tạo ra từ embedding_fn). Các record này được lưu trong một list nội bộ (in-memory).
    - Similarity: Sử dụng công thức Cosine Similarity để tính điểm tương đồng giữa vector truy vấn và toàn bộ vector trong kho lưu trữ, sau đó sắp xếp giảm dần theo điểm số để lấy ra top-k kết quả tốt nhất.

**`search_with_filter` + `delete_document`** — approach:

Để lọc (filter), tôi duyệt qua metadata của từng chunk; nếu metadata thỏa mãn điều kiện (ví dụ: source == 'document_1'), tôi mới tiến hành tính similarity. Việc xóa được thực hiện bằng cách loại bỏ các phần tử có doc_id trùng khớp khỏi danh sách dữ liệu đang lưu trong bộ nhớ

### KnowledgeBaseAgent

**`answer`** — approach:

Agent thực hiện quy trình RAG bằng cách truy vấn EmbeddingStore để lấy top-k đoạn văn liên quan đến câu hỏi. Các đoạn này được tổng hợp thành context có đánh số và kèm metadata để hỗ trợ truy xuất thông tin rõ ràng.

Sau đó, context và câu hỏi được đưa vào prompt theo cấu trúc rõ ràng (ngữ cảnh + câu hỏi + yêu cầu chỉ trả lời dựa trên context), rồi gửi tới LLM để sinh câu trả lời.

Vai trò của agent là cầu nối giữa retrieval và generation, giúp tăng độ chính xác và giảm hiện tượng “hallucination” bằng cách ép mô hình chỉ dựa trên dữ liệu đã truy xuất.
### Test Results

```
# Paste output of: pytest tests/ -v
```

**Số tests pass:** 42 / 42
tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED                           [  2%] 
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED                                    [  4%] 
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED                             [  7%] 
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED                              [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED                                   [ 11%] 
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED                   [ 14%] 
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED                         [ 16%] 
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED                          [ 19%] 
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED                        [ 21%] 
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED                                          [ 23%] 
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED                          [ 26%] 
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED                                     [ 28%] 
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED                                 [ 30%] 
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED                                           [ 33%] 
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED                  [ 35%] 
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED                      [ 38%] 
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED                [ 40%] 
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED                      [ 42%] 
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED                                          [ 45%] 
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED                            [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED                              [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED                                    [ 52%] 
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED                         [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED                           [ 57%] 
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED               [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED                            [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED                                     [ 64%] 
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED                                    [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED                               [ 69%] 
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED                           [ 71%] 
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED                      [ 73%] 
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED                          [ 76%] 
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED                                [ 78%] 
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED                          [ 80%] 
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED       [ 83%] 
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED                     [ 85%] 
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED                    [ 88%] 
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED        [ 90%] 
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED                   [ 92%] 
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED            [ 95%] 
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED  [ 97%] 
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED      [100%] 


---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-------------|-------------|---------|--------------|-------|
| 1 | Sinh viên phải hoàn thành đủ tín chỉ để tốt nghiệp. | Muốn ra trường, sinh viên cần tích lũy đủ tín chỉ. | High | 0.7827 | ✅ |
| 2 | Nhà trường tổ chức kỳ thi cuối kỳ. | Hôm nay thời tiết rất đẹp. | Low | 0.4445 | ✅ |
| 3 | Hiệu trưởng do Hội đồng trường bổ nhiệm. | Hội đồng trường có quyền bổ nhiệm Hiệu trưởng. | High | 0.9394 | ✅ |   4 | Sinh viên phải tuân thủ nội quy học tập. | Thư viện có nhiều sách tham khảo. | Low | 0.5364 | ✅ |
| 4 | Sinh viên phải tuân thủ nội quy học tập. | Thư viện có nhiều sách tham khảo. | Low | 0.5364 | ✅ |
| 5 | Trường đại học hoạt động theo mô hình phi lợi nhuận. | Mô hình giáo dục không vì lợi nhuận được áp dụng tại trường. | High | 0.7625 | ✅ |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> Kết quả bất ngờ nhất là Cặp 2 (hai câu hoàn toàn khác biệt) vẫn có điểm số lên tới **0.4445**. Điều này cho thấy embedding không chỉ dựa vào nghĩa sâu mà còn bị ảnh hưởng bởi từ vựng chung, cấu trúc câu hoặc ngữ cảnh bề mặt. Nói cách khác, embeddings biểu diễn nghĩa theo kiểu “gần đúng” trong không gian vector, chứ không thực sự hiểu logic như con người, nên đôi khi vẫn nhầm lẫn giữa các câu có từ ngữ giống nhau nhưng khác ý nghĩa.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | Cơ cấu tổ chức của Trường Đại học VinUni bao gồm những thành phần nào? | Cơ cấu tổ chức bao gồm: (1) Hội đồng trường, (2) Ban giám hiệu (Hiệu trưởng & các Phó Hiệu trưởng), (3) Hội đồng Khoa học và Đào tạo Trường, (4) Các phòng ban chức năng, (5) Các đơn vị chuyên môn (Khoa, Viện, Trung tâm), (6) Các đơn vị hỗ trợ (thư viện, dịch vụ), (7) Các đoàn thể và tổ chức xã hội. |
| 2 | Sứ mệnh và Tầm nhìn của Trường Đại học VinUni là gì? | Sứ mệnh: Đào tạo nguồn nhân lực tinh hoa, có trình độ, kỹ năng, vốn sống và khát vọng cống hiến cho bản thân, xã hội và kinh tế tri thức toàn cầu. Tầm nhìn: Là trường đại học tư thục phi lợi nhuận theo chuẩn mực quốc tế, tạo đột phá chất lượng giáo dục và đạt đẳng cấp thế giới trong 30 năm từ ngày thành lập. Giá trị cốt lõi: Xuất sắc. |
| 3 | Hội đồng trường có những nhiệm vụ và quyền hạn gì? | Hội đồng trường: (1) Đề xuất chiến lược, kế hoạch hoạt động; (2) Quyết định định hướng tuyển sinh, mở ngành, đào tạo, hoạt động khoa học; (3) Quyết định cơ cấu tổ chức, tuyển dụng, đánh giá cán bộ; (4) Quyết định chính sách học phí, hỗ trợ tài chính; (5) Phê duyệt kế hoạch tài chính, báo cáo hàng năm; (6) Giám sát thực hiện quyết định, tuân thủ pháp luật; (7) Quyết định bổ nhiệm/bãi nhiệm Hiệu trưởng. |
| 4 | Quyền tự chủ của Trường Đại học VinUni được quy định như thế nào? | Trường thực hiện quyền tự chủ trong: (1) Học thuật và hoạt động chuyên môn, (2) Tổ chức và nhân sự, (3) Tài chính và tài sản, theo quy định của Luật giáo dục đại học. Trường phân quyền tự chủ và trách nhiệm đến từng đơn vị, cán bộ quản lý theo Cẩm nang Phân quyền. |
| 5 | Nhà đầu tư của VinUni là ai và có những trách nhiệm, quyền hạn gì? | Nhà đầu tư là Công ty TNHH Giáo dục và đào tạo VinAcademy, có quyền: (1) Thông qua chiến lược, kế hoạch phát triển; (2) Quyết định vốn góp, dự án đầu tư; (3) Cử/miễn nhiệm thành viên Hội đồng; (4) Ban hành, sửa đổi quy chế tài chính; (5) Góp vốn đầy đủ, đúng hạn; (6) Thành lập Ban kiểm soát; (7) Quyết định tổ chức lại, giải thể Trường theo pháp luật. |

### Kết Quả Của Tôi

| # | Query                                                                  | Top-1 Retrieved Chunk (tóm tắt)                                     | Score | Relevant?       | Agent Answer (tóm tắt)                                   |
| - | ---------------------------------------------------------------------- | ------------------------------------------------------------------- | ----- | --------------- | -------------------------------------------------------- |
| 1 | Cơ cấu tổ chức của Trường Đại học VinUni bao gồm những thành phần nào? | Cơ cấu tổ chức của một Khoa gồm Trưởng khoa và các bộ môn...        | 0.868 | Có              | Trả lời đúng về cơ cấu cấp Khoa/Viện.                    |
| 2 | Sứ mệnh và Tầm nhìn của Trường Đại học VinUni là gì?                   | QUY CHẾ TỔ CHỨC VÀ HOẠT ĐỘNG CỦA TRƯỜNG ĐẠI HỌC VINUNI...           | 0.790 | Không trực tiếp | Agent cần thêm ngữ cảnh để trả lời đúng sứ mệnh.         |
| 3 | Hội đồng trường có những nhiệm vụ và quyền hạn gì?                     | Điều 10. Hội đồng trường...                                         | 0.774 | Có              | Trả lời chính xác các nhiệm vụ của Hội đồng trường.      |
| 4 | Quyền tự chủ của Trường Đại học VinUni được quy định như thế nào?      | Nhà đầu tư có trách nhiệm và quyền hạn...                           | 0.806 | Một phần        | Trả lời chưa đầy đủ, tập trung vào quyền của Nhà đầu tư. |
| 5 | Nhà đầu tư của VinUni là ai và có những trách nhiệm, quyền hạn gì?     | Điều 9. Nhà đầu tư: Nhà đầu tư ban đầu và là thành viên sáng lập... | 0.748 | Có              | Trả lời đầy đủ về vai trò của Nhà đầu tư.                |


**Bao nhiêu queries trả về chunk relevant trong top-3?** 4 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
Học được cách thiết kế pipeline RAG rõ ràng hơn, đặc biệt là cách tách riêng các bước chunking, embedding và retrieval thay vì gộp chung

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**

Qua demo, mình thấy một số nhóm tối ưu tốt phần retrieval bằng cách thử nhiều chiến lược chunking khác nhau để cải thiện độ liên quan của kết quả. Đồng thời, việc họ xây prompt chặt chẽ cho LLM giúp giảm sai lệch và làm câu trả lời sát ngữ cảnh hơn rõ rệt.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> Nếu làm lại, tôi sẽ đầu tư thêm vào bước **Data Cleaning**. Ví dụ: loại bỏ các số trang, tiêu đề đầu trang/cuối trang (header/footer) rác trước khi đưa vào chunking. Những đoạn rác này thường xuyên làm "nhiễu" vector embedding, dẫn đến việc agent đôi khi lấy nhầm các đoạn nội dung không mong muốn.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **100 / 100** |
