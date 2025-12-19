
## Task 1: Leet Q142
Open DSA.ipynb to view the soln, copy and paste it in https://leetcode.com/problems/linked-list-cycle-ii/description/

## Task 2: Gemini API Integration (Flask)

### Description
A Flask application that exposes a `/generate` endpoint.  
It accepts a prompt as input, sends it to the Gemini model using an API key, and returns the generated response.

---

### Requirements
```bash
pip install flask google-genai
```

---

### Environment Variable
Set the API key before running the application:

```bash
export GOOGLE_API_KEY="your_api_key_here"
```

(Windows PowerShell)
```powershell
setx GOOGLE_API_KEY "your_api_key_here"
```

---

### Run the Application
```bash
python app.py
```

---

### API Endpoint

**POST**
```
http://127.0.0.1:5000/generate
```

**Request Body**
```json
{
  "prompt": "Explain how AI works in one sentence"
}
```

**Response**
```json
{
  "response": "AI enables machines to learn from data and make decisions."
}
```

---

### What This Task Demonstrates
- Simple Flask API setup
- Forwarding prompts to Gemini using an API key
- Returning generated responses

---

## Task 3: PDF Similarity Search Using Hugging Face intfloat model

### Description
This script performs semantic/similarity search on a PDF file.  
It extracts text from the PDF, splits it into chunks, creates embeddings using `intfloat/e5-small-v2`, and finds the most relevant chunk for a given query.

---

### Requirements
```bash
pip install sentence-transformers pypdf numpy
```

---

### How It Works
1. Extract text from a PDF file
2. Split the text into overlapping chunks
3. Generate embeddings for each chunk
4. Embed a query
5. Compute cosine similarity to find the best match

---

### Run the Script
```bash
python similarity_search.py
```

---

### Example Query
```python
query = "query: what is the person's name?"
```

---

### Example Output
```text
Best matching passage: Rakeen Harmain Khan
```

---

### What This Task Demonstrates
- PDF text extraction
- Semantic similarity search
- Usage of `intfloat/e5-small-v2`
- Cosine similarity via dot product using numpy library on normalized embeddings

---

## Notes
- `passage:` and `query:` prefixes are required for E5 models, without them it'll throw an error
- Embeddings are normalized to allow cosine similarity using dot product

