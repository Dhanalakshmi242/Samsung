from gensim.models import Word2Vec #Word2Vec is a pre trained model..its like mini LLM
sentences=[["i","love","machine","learning"],
           ["machine","learning","is","fun"],
           ["deep","learning","uses","neural","networks"],
           ["i","love","artificial","intelligence"]]
model=Word2Vec(sentences,vector_size=100,window=5,min_count=1,workers=4)
print(model.wv["machine"])
print(model.wv.most_similar("learning"))
print(model.wv.similarity("machine","learning"))