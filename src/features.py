"""TF-IDF feature construction. Vectorisers are fitted on training titles only."""

import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

CFG = {
    'word': dict(ngram_range=(1, 2), min_df=2),
    'char': dict(analyzer='char_wb', ngram_range=(2, 5), min_df=2),
}


def text(df, col):
    return df[col].fillna('').astype(str)


def build(train, eval_frames, rep, use_company=False):
    """Fit on `train`, transform every frame in `eval_frames`.

    Returns a list of sparse matrices in the same order as `eval_frames`.
    """
    title_vec = TfidfVectorizer(**CFG[rep]).fit(text(train, 'title'))
    vecs = {'title': title_vec}
    if use_company:
        vecs['company'] = TfidfVectorizer(**CFG[rep]).fit(text(train, 'company'))

    def transform(df):
        return sp.hstack([v.transform(text(df, c)) for c, v in vecs.items()]).tocsr()

    return [transform(df) for df in eval_frames], sum(len(v.vocabulary_) for v in vecs.values())
