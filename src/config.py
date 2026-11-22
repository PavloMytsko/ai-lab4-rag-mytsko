# Параметри лабораторної роботи №4
# Варіант 10

VARIANT = 10

DOC_PATH = "data/document.pdf"

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Для моделі MiniLM службові префікси не потрібні
QUERY_PREFIX = ""
PASSAGE_PREFIX = ""

# Формат: назва конфігурації: (chunk_size, chunk_overlap)
CHUNKS = {
    "A": (128, 16),
    "B": (256, 32),
}

LLM_MODEL = "qwen2.5:3b"

# Початкові значення — уточнимо після оцінювання пошуку
TOP_K = 5
THRESHOLD = 0.55
RETRIEVAL_CONFIG = "B"
RETRIEVAL_METHOD = "hybrid"

# За методичкою SEED дорівнює номеру варіанта
SEED = VARIANT
