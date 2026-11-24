"""
트랙 D(진화 시뮬레이션)에 넘길 점수 함수.

2단계 v2에서 가장 좋았던 설정(정렬 전체 원-핫 + 원본 CDR3 n-gram)으로 분류 모델을
학습한 뒤, "이 서열이 목표 항원에 결합할 확률"을 점수로 돌려준다.

★ 반드시 지킬 것
  여기서 나오는 숫자는 **모델이 예측한 확률**이지 실제 항체 친화도(Kd)가 아니다.
  보고서에 "친화도가 올랐다"고 쓰면 틀린 것이고, "모델 점수가 올랐다"고 써야 한다.

사용법 (트랙 D):
    import sys; sys.path.insert(0, "scripts")
    from stage2_scoring_model import AntigenScoringModel

    scorer = AntigenScoringModel(target_class="SARS-CoV-2_Spike")
    scores = scorer.score(["EVQLVESGGG...", ...])   # 정렬된 120자 문자열 리스트

처음 호출할 때 모델을 학습하고 `results/trackA_scoring_model.joblib` 에 저장한다.
두 번째부터는 저장된 것을 불러오므로 빠르다.

직접 실행하면 자기 점검을 한다:
    python scripts/stage2_scoring_model.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    PATHS, REGIONS, ScoringModel, encode_onehot, identity_split, load_dataset,
)
from stage2_classify_v2 import extract_cdr3  # noqa: E402

from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

MODEL_PATH = PATHS["results"] / "trackA_scoring_model.joblib"
AA_INDEX = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
GAP_INDEX = 20


def _matrix_from_sequences(sequences):
    return np.array([[AA_INDEX.get(c, GAP_INDEX) for c in s] for s in sequences],
                    dtype=np.uint8)


def _cdr3_from_aligned(sequence: str) -> str:
    """
    정렬된 문자열에서 CDR3 를 얻는다.

    정렬 문자열에는 갭이 들어 있으므로 먼저 갭을 빼서 원본에 가까운 서열로 되돌린 뒤
    stage2_classify_v2.extract_cdr3() 와 같은 규칙으로 자른다.
    (정렬이 이미 CDR3 를 자른 상태이므로 여기서 얻는 CDR3 도 잘린 것이다.
     이 점은 한계로 기록한다 — 트랙 D가 만들어내는 변이 서열은 정렬 좌표 위에만 있다.)
    """
    ungapped = sequence.replace("-", "")
    return extract_cdr3(ungapped) or ""


class AntigenScoringModel(ScoringModel):
    """목표 항원 클래스에 대한 예측 확률을 점수로 쓰는 ScoringModel."""

    def __init__(self, target_class: str = "SARS-CoV-2_Spike", retrain: bool = False):
        self.target_class = target_class
        self.name = f"antigen_prob[{target_class}]"
        if MODEL_PATH.exists() and not retrain:
            import joblib
            bundle = joblib.load(MODEL_PATH)
            self.model = bundle["model"]
            self.vectorizer = bundle["vectorizer"]
            self.classes = list(bundle["classes"])
            self.test_macro_f1 = bundle.get("test_macro_f1")
        else:
            self._train()
        if self.target_class not in self.classes:
            raise ValueError(f"{self.target_class} 는 학습된 클래스에 없다: {self.classes}")
        self.target_index = self.classes.index(self.target_class)

    def _train(self):
        data = load_dataset(main_classes_only=True, min_class_size=30)
        labels = np.array(data.labels)
        train_idx, test_idx, _ = identity_split(data)

        cdr3_list = [_cdr3_from_aligned(s) for s in data.sequences]
        self.vectorizer = CountVectorizer(analyzer="char", ngram_range=(1, 3),
                                          min_df=5, lowercase=False)
        self.vectorizer.fit([cdr3_list[i] for i in train_idx])

        features = self._features(data.sequences, cdr3_list)
        self.model = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1,
                                        class_weight="balanced")
        self.model.fit(features[train_idx], labels[train_idx])
        self.classes = list(self.model.classes_)

        predicted = self.model.predict(features[test_idx])
        self.test_macro_f1 = float(
            f1_score(labels[test_idx], predicted, average="macro", zero_division=0))

        import joblib
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "vectorizer": self.vectorizer,
                     "classes": self.classes, "test_macro_f1": self.test_macro_f1},
                    MODEL_PATH)
        print(f"모델 학습 완료. 시험 macro F1 = {self.test_macro_f1:.3f}")
        print(f"저장: {MODEL_PATH}")

    def _features(self, sequences, cdr3_list=None):
        if cdr3_list is None:
            cdr3_list = [_cdr3_from_aligned(s) for s in sequences]
        onehot = encode_onehot(_matrix_from_sequences(sequences), include_gap=True)
        ngram = self.vectorizer.transform(cdr3_list).toarray().astype(np.float32)
        lengths = np.array([[len(s)] for s in cdr3_list], dtype=np.float32)
        return np.hstack([onehot, ngram, lengths])

    def score(self, sequences):
        """정렬된 문자열 리스트 -> (n,) 목표 클래스 예측 확률. 클수록 좋음."""
        if isinstance(sequences, str):
            sequences = [sequences]
        probabilities = self.model.predict_proba(self._features(list(sequences)))
        return probabilities[:, self.target_index]


if __name__ == "__main__":
    data = load_dataset(main_classes_only=True, min_class_size=30)
    scorer = AntigenScoringModel(target_class="SARS-CoV-2_Spike", retrain=True)

    scores = scorer.score(data.sequences)
    labels = np.array(data.labels)
    target = labels == scorer.target_class

    print()
    print(f"점수 함수 자기 점검 — 목표 클래스 {scorer.target_class}")
    print(f"  목표 클래스 서열 {int(target.sum())}개  평균 점수 {scores[target].mean():.3f}")
    print(f"  그 외 서열 {int((~target).sum())}개  평균 점수 {scores[~target].mean():.3f}")
    print(f"  (목표 쪽이 더 높아야 정상이다)")
    print()
    print("  무작위로 바꾼 서열의 점수가 내려가는지 확인:")
    rng = np.random.default_rng(0)
    AA = "ACDEFGHIKLMNPQRSTVWY"
    mutated = []
    for seq in [s for s, t in zip(data.sequences, target) if t][:50]:
        chars = list(seq)
        positions = [i for i, c in enumerate(chars) if c != "-"]
        for pos in rng.choice(positions, size=15, replace=False):
            chars[pos] = AA[rng.integers(20)]
        mutated.append("".join(chars))
    original_scores = scorer.score([s for s, t in zip(data.sequences, target) if t][:50])
    mutated_scores = scorer.score(mutated)
    print(f"    원본 50개 평균      {original_scores.mean():.3f}")
    print(f"    15군데 변이 후 평균 {mutated_scores.mean():.3f}")
    print(f"    (변이 후가 더 낮아야 점수 함수가 쓸모 있다)")
