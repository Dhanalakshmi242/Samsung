#Coherence Score
#A coherence Score measures the semantic 

from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary
import gensim

dictionary = Dictionary([doc.split() for doc in documents])
corpus = [dictionary.doc2bow(doc.split()) for doc in documents]
topic_word_dist = lda_model.components_

gensim_topics = []
for topic_idx, topic in enumerate(topic_word_dist):
    top_words = [dictionary[i] for i in topic.argsort()[:-num_components - 1:-1]]
    gensim_topics.append(top_words)

coherence_model = CoherenceModel(
    topics=gensim_topics,
    texts=[doc.split() for doc in documents],
    dictionary=dictionary,
    coherence='c_v'
)

coherence_score = coherence_model.get_coherence()
print(f"Coherence Score: {coherence_score}")