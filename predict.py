import json
import re
import string
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForTokenClassification
import config

# Set of interpunction to be ignored, change as you wish
PUNCTUATION_SET = set(string.punctuation) | {"„", "“", "–", "—", "…"}

def load_model_and_tokenizer():
    print(f"Loading model from {config.MODEL_SAVE_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_SAVE_PATH)
    model = AutoModelForTokenClassification.from_pretrained(config.MODEL_SAVE_PATH)
    model.eval()
    
    # Load model on GPU if available, use CPU if not
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model loaded on {device}.")
    return model, tokenizer, device

def tokenize_clean_words(item):
    """
    Works with raw text (str), list of words,
    or annotated dictionaries {"words": [...], "labels": [...]}
    removes interpunction, so it wouldnt be mistakenly used as sepparate entries
    """
    if isinstance(item, dict) and "words" in item:
        raw_words = item["words"]
    elif isinstance(item, list):
        raw_words = item
    elif isinstance(item, str):
        # splits sentence into words, removes interpunction (supports words like "e-shop")
        raw_words = re.findall(r'\w+(?:-\w+)*', item)
    else:
        return [], ""

    # filter out interpunction from weve set above
    clean_words = []
    for w in raw_words:
        w_stripped = w.strip(string.punctuation + "„“–—…")
        if w_stripped and w_stripped not in PUNCTUATION_SET:
            clean_words.append(w_stripped)

    display_sentence = " ".join(raw_words) if not isinstance(item, str) else item.strip()
    return clean_words, display_sentence

def predict_sentences(sentences, model, tokenizer, device, threshold=0.7):
    # check for type of entry
    if isinstance(sentences, (str, dict)):
        sentences = [sentences]

    results = []

    for item in sentences:
        words, display_sentence = tokenize_clean_words(item)
        if not words:
            continue

        inputs = tokenizer(
            words,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=config.MAX_LEN
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).squeeze(0)

        word_ids = inputs.word_ids(batch_index=0)
        word_has_anglicism = {}

        # check subword tokens, compare if at least one crossed the threshold
        for idx, word_idx in enumerate(word_ids):
            if word_idx is not None:
                if word_idx not in word_has_anglicism:
                    word_has_anglicism[word_idx] = False
                
                prob_anglicism = probs[idx][1].item()
                if prob_anglicism >= threshold:
                    word_has_anglicism[word_idx] = True

        # take all found anglicisms
        detected_anglicisms = [
            words[word_idx] 
            for word_idx, is_ang in sorted(word_has_anglicism.items()) 
            if is_ang
        ]

        results.append({
            "sentence": display_sentence,
            "clean_words": words,
            "has_anglicism": len(detected_anglicisms) > 0,
            "count": len(detected_anglicisms),
            "detected_words": detected_anglicisms
        })

    return results

if __name__ == "__main__":
    # load model
    model, tokenizer, device = load_model_and_tokenizer()
    
    print("\nZadaj vetu (alebo JSON riadok z datasetu) na analýzu. Pre ukončenie napíš 'exit'.")
    while True:
        user_input = input("\n> ").strip()
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if not user_input:
            continue

        # check for .json
        if user_input.startswith("{") and user_input.endswith("}"):
            try:
                parsed_input = json.loads(user_input)
            except json.JSONDecodeError:
                parsed_input = user_input
        else:
            parsed_input = user_input

        results = predict_sentences(parsed_input, model, tokenizer, device, threshold=0.7)
        
        for res in results:
            status = f"Has {res['count']} anglicism(s)." if res["has_anglicism"] else "No anglicism."
            print(f"Sentence: {res['sentence']}")
            print(f"Result:   {status}")
            if res["has_anglicism"]:
                print(f"Detected: {', '.join(res['detected_words'])}")
