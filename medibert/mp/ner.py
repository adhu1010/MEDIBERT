from transformers import pipeline, AutoTokenizer
from pypdf import PdfReader

# model_name = 'HUMADEX/english_medical_ner'
# Initialize the tokenizer and pipeline
model_name =  "blaze999/Medical-NER"
tokenizer = AutoTokenizer.from_pretrained(model_name)
ner_pipeline = pipeline(
    "token-classification",  # Changed to token-classification for this model
    model=model_name,  # Using the Medical-NER model
    tokenizer=tokenizer,
    aggregation_strategy="simple"  # How to combine subword predictions
)

def read_pdf(file_path):
    """
    Read and extract text from a PDF file
    Args:
        file_path (str): Path to the PDF file
    Returns:
        str: Extracted text from the PDF
    """
    try:
        reader = PdfReader(file_path)
        text = "\n".join(
            page.extract_text() 
            for page in reader.pages 
            if page.extract_text()
        )
        return text
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return None

def chunk_text(text, max_length=512):
    """
    Split text into chunks that respect the model's max token length
    Args:
        text (str): Text to split
        max_length (int): Maximum number of tokens per chunk
    Returns:
        list: List of text chunks
    """
    # Tokenize the full text
    tokens = tokenizer.tokenize(text)
    chunks = []
    current_chunk = []
    current_length = 0

    for token in tokens:
        # Add special tokens length (CLS and SEP)
        token_length = 1
        if current_length + token_length > max_length - 2:  # -2 for [CLS] and [SEP]
            # Save current chunk
            if current_chunk:
                chunks.append(tokenizer.convert_tokens_to_string(current_chunk))
            # Start new chunk
            current_chunk = [token]
            current_length = token_length
        else:
            current_chunk.append(token)
            current_length += token_length

    # Add the last chunk if it exists
    if current_chunk:
        chunks.append(tokenizer.convert_tokens_to_string(current_chunk))

    return chunks

def process_ner(text):
    """
    Process text through NER pipeline and print results
    Args:
        text (str): Text to analyze
    """
    try:
        chunks = chunk_text(text)
        all_results = []
        for chunk in chunks:
            if chunk.strip():
                results = ner_pipeline(chunk)
                all_results.extend(results)
        
        # Convert pipeline results to entity format needed by relationship functions
        entities = []
        for entity in all_results:
            entities.append({
                "text": entity['word'],
                "type": entity['entity_group'].replace('B-', '').replace('I-', ''),
                "start": entity['start'],
                "end": entity['end'],
                "score": entity['score']
            })
        entities_by_type_1 = {
            'DISEASE': [],
            'SYMPTOM': [],
            'DRUG': [],
            'TREATMENT': [],
            'TEST': [],
            'BODY_PART': [],
            'MEDICAL_DEVICE': [],
            'FINDING': [],
            'AGE':[],
            'SEX' : [],
            'CLINICAL_EVENT':[],
            'DETAILED_DESCRIPTION':[]
        }
        # Print NER results
        print("\nNamed Entities Found:")
        print("-" * 50)
        entities_by_type = {}
        for entity in all_results:
            entity_type = entity['entity_group'].replace('B-', '').replace('I-', '')
            entity_word = entity['word']
            score = entity['score']
            
            if entity_type not in entities_by_type:
                entities_by_type[entity_type] = []
            entities_by_type[entity_type].append((entity_word, score))
        
        for entity_type, entities_list in entities_by_type.items():
            print(f"\n{entity_type}:")
            print("-" * 30)
            
            for word, score in entities_list:
                if entity_type in entities_by_type_1:
                    entities_by_type_1[entity_type].append([word,score.item()])
                else:
                    entities_by_type_1[entity_type] = [word,score]
                print(f"Term: {word}")
                print(f"Confidence: {score:.2f}")
                print("-" * 20)
        
        # Find relationships
        relationships = extract_relationships(text, entities)
        print("\nRelationships Found:")
        print(relationships)
        return entities_by_type_1
            
    except Exception as e:
        print(f"Error during NER processing: {e}")
        print(f"Error type: {type(e)}")
        import traceback
        print(traceback.format_exc())
        return None

def extract_relationships(text, entities):
    """
    Find disease relationships based on text context
    Returns: List of relationships between entities
    """
    relationships = []
    
    # Get all disease entities
    diseases = [e for e in entities if e["type"] == "DISEASE"]
    
    for disease in diseases:
        # Find related entities in nearby text
        related = {
            "medications": find_nearby_entities(disease, entities, "DRUG", 10),
            "tests": find_nearby_entities(disease, entities, "TEST", 15),
            "severity": find_severity(disease, entities)
        }
        
        # Find treatment patterns ("for X" or "to treat Y")
        related["treatments"] = find_patterns(text, disease, "TREATMENT", entities)
        
        relationships.append({
            "disease": disease["text"],
            "details": related
        })
    
    return relationships

def find_nearby_entities(source_entity, all_entities, target_type, window=5):
    """
    Find entities of specific type near a source entity
    window: Number of words to check before/after
    """
    nearby = []
    for entity in all_entities:
        if entity["type"] == target_type:
            if (entity["start"] >= source_entity["start"] - window and
                entity["end"] <= source_entity["end"] + window):
                nearby.append(entity["text"])
    return nearby

def find_severity(disease_entity, all_entities):
    """
    Find severity terms associated with a disease
    """
    severity_terms = ["mild", "moderate", "severe", "acute", "chronic"]
    return [
        e["text"] for e in all_entities
        if e["type"] == "FINDING" and
        any(term in e["text"].lower() for term in severity_terms) and
        abs(e["start"] - disease_entity["start"]) < 8
    ]

def find_patterns(full_text, disease_entity, target_type, entities):
    """
    Find treatment patterns using sentence structure
    """
    patterns = [
        ("treat", "with"),
        ("managed", "using"),
        ("therapy for", "is")
    ]
    
    treatments = []
    disease_text = disease_entity["text"]
    
    for pattern in patterns:
        if f"{pattern[0]} {disease_text} {pattern[1]}" in full_text:
            nearby = find_nearby_entities(disease_entity, entities, target_type, 12)
            treatments.extend(nearby)
    
    return list(set(treatments))

# Read and process the PDF file
# try:
#     document_text = read_pdf("text.pdf")
#     if document_text:
#         print("Extracted text:")
#         print(document_text)
#         print("\nPerforming Named Entity Recognition...")
#         a = process_ner(document_text)
#         print(a)
#     else:
#         print("No text could be extracted from the PDF")
# except FileNotFoundError:
#     print("PDF file 'text.pdf' not found. Please check the file path.")
