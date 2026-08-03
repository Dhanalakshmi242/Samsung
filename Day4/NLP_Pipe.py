import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

# Download NLTK resources (only needed the first time)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

def nlp_pipeline(raw_text):
    results = {}

    # 1. Tokenization
    words = word_tokenize(raw_text.lower())
    results['word_tokens'] = words

    results['sentence_tokens'] = sent_tokenize(raw_text)

    # 2. Stop Word Removal
    stop_words = set(stopwords.words('english'))

    filtered_words = [
        word for word in words
        if word not in stop_words and word.isalpha()
    ]

    results['filtered_words'] = filtered_words

    # 3. Stemming
    stemmer = PorterStemmer()

    stemmed_words = [
        stemmer.stem(word)
        for word in filtered_words
    ]

    results['stemmed_words'] = stemmed_words

    # 4. Lemmatization
    lemmatizer = WordNetLemmatizer()

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in filtered_words
    ]

    results['lemmatized_words'] = lemmatized_words

    # 5. POS Tagging
    pos_tags = pos_tag(word_tokenize(raw_text))

    results['pos_tags'] = pos_tags

    return results


# Sample Text
sample_text_for_pipeline = (
    "Natural Language Processing is a rapidly evolving field. "
    "Researchers are constantly developing new algorithms and models "
    "to understand human language more effectively."
)

pipeline_results = nlp_pipeline(sample_text_for_pipeline)

print("\n------ NLP Pipeline Results ------")

for step, result in pipeline_results.items():
    print(f"\n{step.replace('_', ' ').title()}:")
    print(result)