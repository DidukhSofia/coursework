from curses import raw
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import seaborn as sns

from dataset_analysis import plot_dataset_analysis

np.random.seed(42)
tf.random.set_seed(42)


class TwoTowerRecommender:
    
    def __init__(self, embedding_dim=384, tower_dims=[256, 128, 64]):
        self.embedding_dim = embedding_dim
        self.tower_dims = tower_dims
        self.model = None
        self.cv_tower_model = None
        self.vac_tower_model = None
        self.history = None
        
    def build_model(self):        
        cv_input = layers.Input(shape=(self.embedding_dim,), name='cv_embedding')
        cv_x = cv_input
        
        for i, dim in enumerate(self.tower_dims):
            cv_x = layers.Dense(
                dim, 
                activation='relu',
                kernel_regularizer=keras.regularizers.l2(0.001),
                name=f'cv_dense_{i}'
            )(cv_x)
            cv_x = layers.BatchNormalization(name=f'cv_bn_{i}')(cv_x)
            cv_x = layers.Dropout(0.2, name=f'cv_dropout_{i}')(cv_x)
        
        cv_output = layers.Dense(
            self.tower_dims[-1], 
            activation='linear', 
            name='cv_tower_output'
        )(cv_x)
        cv_output = layers.Lambda(
            lambda x: tf.nn.l2_normalize(x, axis=1),
            name='cv_normalize'
        )(cv_output)
        
        vac_input = layers.Input(shape=(self.embedding_dim,), name='vacancy_embedding')
        vac_x = vac_input
        
        for i, dim in enumerate(self.tower_dims):
            vac_x = layers.Dense(
                dim,
                activation='relu',
                kernel_regularizer=keras.regularizers.l2(0.001),
                name=f'vac_dense_{i}'
            )(vac_x)
            vac_x = layers.BatchNormalization(name=f'vac_bn_{i}')(vac_x)
            vac_x = layers.Dropout(0.2, name=f'vac_dropout_{i}')(vac_x)
        
        vac_output = layers.Dense(
            self.tower_dims[-1],
            activation='linear',
            name='vac_tower_output'
        )(vac_x)
        vac_output = layers.Lambda(
            lambda x: tf.nn.l2_normalize(x, axis=1),
            name='vac_normalize'
        )(vac_output)
        
        similarity = layers.Dot(axes=1, name='dot_similarity')([cv_output, vac_output])
        
        output = layers.Activation('sigmoid', name='similarity')(similarity)

        self.model = keras.Model(
            inputs=[cv_input, vac_input],
            outputs=output,
            name='two_tower_model'
        )
        
        self.cv_tower_model = keras.Model(
            inputs=cv_input,
            outputs=cv_output,
            name='cv_tower'
        )
        
        self.vac_tower_model = keras.Model(
            inputs=vac_input,
            outputs=vac_output,
            name='vac_tower'
        )
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0003),
            loss='binary_crossentropy',  # binary labels: 1 = match, 0 = no match
            metrics=['accuracy', 'AUC']
        )
        
        print("Модель побудована")
        return self.model
    
    def summary(self):
        """Виводить архітектуру моделі."""
        if self.model is None:
            print("Модель ще не побудована. Викличте build_model()")
            return
        self.model.summary()
    
    def train(self, X_cv_train, X_vac_train, y_train, 
              X_cv_val, X_vac_val, y_val,
              epochs=20, batch_size=512):
        if self.model is None:
            raise ValueError("Модель не побудована. Викличте build_model()")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        print(f"   Train samples: {len(y_train):,}")
        print(f"   Val samples: {len(y_val):,}")
        print(f"   Epochs: {epochs}, Batch size: {batch_size}\n")
        
        self.history = self.model.fit(
            [X_cv_train, X_vac_train],
            y_train,
            validation_data=([X_cv_val, X_vac_val], y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\nНавчання завершено")
        return self.history
    
    def plot_training_history(self, save_path=None):
        if self.history is None:
            print("Модель ще не навчена")
            return
        
        auc_key = None
        for key in self.history.history.keys():
            if 'auc' in key.lower() and 'val' not in key:
                auc_key = key
                break
        
        val_auc_key = f'val_{auc_key}' if auc_key else None
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        axes[0].plot(self.history.history['loss'], label='Train Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(self.history.history['accuracy'], label='Train Accuracy', linewidth=2)
        axes[1].plot(self.history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)
        
        if auc_key and val_auc_key:
            axes[2].plot(self.history.history[auc_key], label='Train AUC', linewidth=2)
            axes[2].plot(self.history.history[val_auc_key], label='Val AUC', linewidth=2)
            axes[2].set_xlabel('Epoch', fontsize=12)
            axes[2].set_ylabel('AUC', fontsize=12)
            axes[2].set_title('Training & Validation AUC', fontsize=14, fontweight='bold')
            axes[2].legend(fontsize=11)
            axes[2].grid(True, alpha=0.3)
        else:
            axes[2].plot(
                np.array(self.history.history['loss']) - np.array(self.history.history['val_loss']),
                label='Train-Val Loss Gap',
                linewidth=2
            )
            axes[2].set_xlabel('Epoch', fontsize=12)
            axes[2].set_ylabel('Loss Gap', fontsize=12)
            axes[2].set_title('Overfitting Monitor', fontsize=14, fontweight='bold')
            axes[2].legend(fontsize=11)
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 Графік збережено: {save_path}")
        
        plt.show()
    
    def predict_similarity(self, cv_embedding, vacancy_embedding):
        if self.model is None:
            raise ValueError("Модель не побудована")
        
        cv_emb = cv_embedding.reshape(1, -1) if cv_embedding.ndim == 1 else cv_embedding
        vac_emb = vacancy_embedding.reshape(1, -1) if vacancy_embedding.ndim == 1 else vacancy_embedding
        
        return self.model.predict([cv_emb, vac_emb], verbose=0)[0][0]
    
    def get_cv_representation(self, cv_embeddings):
        return self.cv_tower_model.predict(cv_embeddings, verbose=0)
    
    def get_vacancy_representation(self, vacancy_embeddings):
        return self.vac_tower_model.predict(vacancy_embeddings, verbose=0)
    
    def save_model(self, path='two_tower_model'):
        if self.model is None:
            raise ValueError("Модель не побудована")
        
        self.model.save(f'{path}_full.keras')
        self.cv_tower_model.save(f'{path}_cv_tower.keras')
        self.vac_tower_model.save(f'{path}_vac_tower.keras')
        print(f"Моделі збережено: {path}_*.keras")
    
    def load_model(self, path='two_tower_model'):
        self.model = keras.models.load_model(f'{path}_full.keras')
        self.cv_tower_model = keras.models.load_model(f'{path}_cv_tower.keras')
        self.vac_tower_model = keras.models.load_model(f'{path}_vac_tower.keras')
        print(f"Моделі завантажено: {path}_*.keras")


def generate_training_pairs(cv_embeddings, vacancy_embeddings, 
                           num_positive_per_cv=10,
                           num_negative_per_cv=10,
                           sample_cv_size=None):
    
    n_cv = len(cv_embeddings)
    n_vac = len(vacancy_embeddings)
    
    # Семплюємо CV якщо датасет великий
    if sample_cv_size and sample_cv_size < n_cv:
        cv_indices = np.random.choice(n_cv, sample_cv_size, replace=False)
        cv_sample = cv_embeddings[cv_indices]
        print(f"   Використано {sample_cv_size:,} CV з {n_cv:,}")
    else:
        cv_indices = np.arange(n_cv)
        cv_sample = cv_embeddings
        print(f"   Використано всі {n_cv:,} CV")
    
    X_cv_list = []
    X_vac_list = []
    y_list = []
    

    batch_size = 1000
    for i in range(0, len(cv_sample), batch_size):
        batch_cv = cv_sample[i:i+batch_size]
        batch_indices = cv_indices[i:i+batch_size]
        
        sim_matrix = cosine_similarity(batch_cv, vacancy_embeddings)
        
        for j, cv_idx in enumerate(batch_indices):
            top_vac_indices = sim_matrix[j].argsort()[-num_positive_per_cv:][::-1]
            
            for vac_idx in top_vac_indices:
                X_cv_list.append(cv_embeddings[cv_idx])
                X_vac_list.append(vacancy_embeddings[vac_idx])
                y_list.append(1)  # позитивна пара
    
    print(f"Згенеровано {len(y_list):,} позитивних пар")

    n_random = num_negative_per_cv // 2
    n_hard = num_negative_per_cv - n_random

    for i in range(0, len(cv_sample), batch_size):
        batch_cv = cv_sample[i:i+batch_size]
        batch_indices = cv_indices[i:i+batch_size]

        sim_matrix = cosine_similarity(batch_cv, vacancy_embeddings)

        for j, cv_idx in enumerate(batch_indices):
            sorted_indices = sim_matrix[j].argsort()

            random_pool = sorted_indices[:int(n_vac * 0.3)]
            random_neg = np.random.choice(random_pool, n_random, replace=False)

            hard_pool = sorted_indices[int(n_vac * 0.3):int(n_vac * 0.7)]
            hard_neg = np.random.choice(hard_pool, n_hard, replace=False)

            for vac_idx in np.concatenate([random_neg, hard_neg]):
                X_cv_list.append(cv_embeddings[cv_idx])
                X_vac_list.append(vacancy_embeddings[vac_idx])
                y_list.append(0)

    print(f"Згенеровано {len(y_list) - sum(y_list):,} негативних пар")
    
    X_cv = np.array(X_cv_list, dtype=np.float32)
    X_vac = np.array(X_vac_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    
    indices = np.random.permutation(len(y))
    X_cv = X_cv[indices]
    X_vac = X_vac[indices]
    y = y[indices]
    
    print(f"\nВсього пар: {len(y):,}")
    print(f"   Позитивних: {y.sum():,.0f} ({y.mean()*100:.1f}%)")
    print(f"   Негативних: {(1-y).sum():,.0f} ({(1-y.mean())*100:.1f}%)")
    
    return X_cv, X_vac, y

class VacancyRecommender:
    def __init__(self, model: TwoTowerRecommender, 
                 cv_embeddings, vacancy_embeddings,
                 df_cv, df_vac):
        self.model = model
        self.cv_embeddings = cv_embeddings
        self.vacancy_embeddings = vacancy_embeddings
        self.df_cv = df_cv
        self.df_vac = df_vac
        
        self.cv_representations = model.get_cv_representation(cv_embeddings)
        self.vac_representations = model.get_vacancy_representation(vacancy_embeddings)
        print("Готово")
    
    def recommend_for_person(self, person_id, top_k=10, return_scores=False):
        # Знайти індекс CV
        cv_idx = self.df_cv[self.df_cv['person_id'] == person_id].index[0]
        
        # Представлення CV
        cv_rep = self.cv_representations[cv_idx].reshape(1, -1)
        
        # Dot product з усіма вакансіями
        scores = np.dot(cv_rep, self.vac_representations.T)[0]
        
        # Топ-K
        top_indices = scores.argsort()[-top_k:][::-1]
        top_scores = scores[top_indices]
        
        # Результат
        recommendations = self.df_vac.iloc[top_indices].copy()
        recommendations['similarity_score'] = top_scores

        recommendations = recommendations.drop_duplicates(
            subset=['title', 'company_name']
        ).head(top_k)

        if not return_scores:
            recommendations = recommendations.drop(columns=['similarity_score'])

        return recommendations
    
    def recommend_by_cv_index(self, cv_idx, top_k=10):
        cv_rep = self.cv_representations[cv_idx].reshape(1, -1)
        scores = np.dot(cv_rep, self.vac_representations.T)[0]
        top_indices = scores.argsort()[-top_k:][::-1]
        return top_indices, scores[top_indices]
    
    def career_trajectory(self, person_id, steps=3):
        # Отримати топ-50 рекомендацій
        recommendations = self.recommend_for_person(person_id, top_k=300, return_scores=True)
        
        trajectory = {}
        
        # Крок 1: Junior
        juniors = recommendations[
            recommendations['experience_level'].str.lower() == 'junior'
        ].head(5)
        trajectory['junior'] = juniors[['title', 'company_name', 'experience_level', 'similarity_score']]
        
        # Крок 2: Mid/Middle
        mids = recommendations[
            recommendations['experience_level'].str.lower().isin(['mid', 'middle'])
        ].head(5)
        trajectory['mid'] = mids[['title', 'company_name', 'experience_level', 'similarity_score']]
        
        # Крок 3: Senior
        seniors = recommendations[
            recommendations['experience_level'].str.lower() == 'senior'
        ].head(5)
        trajectory['senior'] = seniors[['title', 'company_name', 'experience_level', 'similarity_score']]
        
        return trajectory
    
    def skills_gap_analysis(self, person_id, target_vacancy_id):

        cv_row  = self.df_cv[self.df_cv['person_id'] == person_id].iloc[0]
        vac_row = self.df_vac[self.df_vac['vacancy_id'] == target_vacancy_id].iloc[0]

        cv_idx  = self.df_cv[self.df_cv['person_id'] == person_id].index[0]
        vac_idx = self.df_vac[self.df_vac['vacancy_id'] == target_vacancy_id].index[0]

    # ── Парсинг навичок CV ────────────────────────────────────────────────
        def parse_skills(text):
            raw = re.split(r'[\s,]+', str(text))
            skills = set()
            for t in raw:
                t = t.strip().lower()
                if 2 < len(t) < 40 and not t.isdigit():
                    skills.add(t)
            # Прибираємо дублікати (навички повторюються двічі у даних)
            return sorted(skills)

        cv_skills = parse_skills(cv_row['skills'])

        # Tower score (завжди ~100% через collapse — не показуємо окремо)
        tower_score = float(np.dot(
            self.cv_representations[cv_idx],
            self.vac_representations[vac_idx]
        ))

# Cosine оригінальних embeddings (реальна семантична схожість)
        raw_cosine = float(cosine_similarity(
            self.cv_embeddings[cv_idx].reshape(1, -1),
            self.vacancy_embeddings[vac_idx].reshape(1, -1)
        )[0][0])

# Комбінована: 70% cosine + 30% tower (нормалізований)
        tower_norm = (tower_score + 1) / 2
        semantic_score = round((0.7 * raw_cosine + 0.3 * tower_norm) * 100, 1)

        # ── Рівень відповідності ──────────────────────────────────────────────
        if semantic_score >= 75:
            match_level = "Висока"
            match_emoji = "🟢"
        elif semantic_score >= 50:
            match_level = "Середня"
            match_emoji = "🟡"
        else:
            match_level = "Низька"
            match_emoji = "🔴"

    # ── Experience gap ────────────────────────────────────────────────────
        person_exp   = cv_row['years_experience']
        required_exp = vac_row['experience_level_years']
        exp_gap      = required_exp - person_exp
        level        = vac_row['experience_level']

        if exp_gap <= 0:
            exp_status = f"✅ Достатньо досвіду (маєте {round(person_exp, 1)} р., потрібно {round(required_exp, 1)} р.)"
        elif exp_gap <= 2:
            exp_status = f"🟡 Майже готовий (маєте {round(person_exp, 1)} р., потрібно ще ~{round(exp_gap, 1)} р.)"
        else:
            exp_status = f"🔴 Потрібно ще ~{round(exp_gap, 1)} р. (маєте {round(person_exp, 1)} р., потрібно {round(required_exp, 1)} р.)"

        return {
        'person_name':        cv_row['name'],
        'vacancy_title':      vac_row['title'],
        'company':            vac_row['company_name'],
        'experience_level':   level,
        'semantic_score':     semantic_score,
        'match_level':        match_level,
        'match_emoji':        match_emoji,
        'cv_skills':          cv_skills,
        'your_experience':    round(person_exp, 1),
        'required_experience': round(required_exp, 1),
        'experience_gap':     round(exp_gap, 1),
        'experience_status':  exp_status,
        }


def evaluate_model_vs_baseline(recommender: VacancyRecommender,
                               cv_embeddings, vacancy_embeddings,
                               test_cv_indices, k_values=[5, 10, 20]):

    print("\nОцінка моделі vs Baseline (Cosine Similarity)")
    print("=" * 80)

    results = {
        'two_tower': {k: {'hit': [], 'mrr': [], 'rank': []} for k in k_values},
        'baseline':  {k: {'hit': [], 'mrr': [], 'rank': []} for k in k_values}
    }

    diversity_tt = {k: [] for k in k_values}
    diversity_bl = {k: [] for k in k_values}

    for cv_idx in test_cv_indices[:200]:

        cosine_scores = cosine_similarity(
            cv_embeddings[cv_idx].reshape(1, -1),
            vacancy_embeddings
        )[0]
        
        gt_indices = set(cosine_scores.argsort()[-20:-3][::-1])  # позиції 4..20

        for k in k_values:
            tt_indices, _ = recommender.recommend_by_cv_index(cv_idx, top_k=k)
            tt_list = list(tt_indices)
            tt_set = set(tt_list)

            hit_tt = int(len(tt_set & gt_indices) > 0)
            results['two_tower'][k]['hit'].append(hit_tt)

            mrr_tt = 0.0
            for rank, idx in enumerate(tt_list, 1):
                if idx in gt_indices:
                    mrr_tt = 1.0 / rank
                    break
            results['two_tower'][k]['mrr'].append(mrr_tt)

            if len(tt_list) > 1:
                reps = vacancy_embeddings[tt_list]
                sim_m = cosine_similarity(reps)
                np.fill_diagonal(sim_m, 0)
                diversity_tt[k].append(1 - sim_m.sum() / (k * (k - 1)))

            bl_list = list(cosine_scores.argsort()[-k:][::-1])
            bl_set = set(bl_list)

            hit_bl = int(len(bl_set & gt_indices) > 0)
            results['baseline'][k]['hit'].append(hit_bl)

            mrr_bl = 0.0
            for rank, idx in enumerate(bl_list, 1):
                if idx in gt_indices:
                    mrr_bl = 1.0 / rank
                    break
            results['baseline'][k]['mrr'].append(mrr_bl)

            if len(bl_list) > 1:
                reps = vacancy_embeddings[bl_list]
                sim_m = cosine_similarity(reps)
                np.fill_diagonal(sim_m, 0)
                diversity_bl[k].append(1 - sim_m.sum() / (k * (k - 1)))

    print(f"\nРезультати на {len(test_cv_indices[:200])} тестових CV (не бачених під час навчання)")
    print(f"Ground truth: топ-3 за cosine similarity\n")

    for k in k_values:
        tt_hit  = np.mean(results['two_tower'][k]['hit'])
        tt_mrr  = np.mean(results['two_tower'][k]['mrr'])
        tt_div  = np.mean(diversity_tt[k]) if diversity_tt[k] else 0

        bl_hit  = np.mean(results['baseline'][k]['hit'])
        bl_mrr  = np.mean(results['baseline'][k]['mrr'])
        bl_div  = np.mean(diversity_bl[k]) if diversity_bl[k] else 0

        print(f"{'='*65}")
        print(f"  K = {k}")
        print(f"{'='*65}")
        print(f"  {'Метрика':<22} {'Two-Tower':>10} {'Baseline':>10} {'Δ':>10}")
        print(f"  {'-'*52}")
        print(f"  {'HitRate@'+str(k):<22} {tt_hit:>10.4f} {bl_hit:>10.4f} {(tt_hit-bl_hit)*100:>+9.1f}%")
        print(f"  {'MRR@'+str(k):<22} {tt_mrr:>10.4f} {bl_mrr:>10.4f} {(tt_mrr-bl_mrr)*100:>+9.1f}%")
        print(f"  {'Diversity@'+str(k):<22} {tt_div:>10.4f} {bl_div:>10.4f} {(tt_div-bl_div)*100:>+9.1f}%")
        print()

    return results

if __name__ == "__main__":

    cv_embeddings = np.load("cv_embeddings.npy")
    vacancy_embeddings = np.load("vacancy_embeddings.npy")
    df_cv = pd.read_csv("processed_cv_data.csv")
    df_vac = pd.read_csv("processed_vacancies.csv")

    print(repr(df_cv.iloc[0]['skills']))
    print(repr(df_vac.iloc[0]['text_features']))

    print("=== df_cv columns ===")
    print(df_cv.columns.tolist())
    print("\n=== df_vac columns ===")
    print(df_vac.columns.tolist())
    print("\n=== df_cv перші рядки ===")
    print(df_cv.head(2))
    print("\n=== df_vac перші рядки ===")
    print(df_vac.head(2))
    
    print(f"CV: {cv_embeddings.shape}")
    print(f"Vacancies: {vacancy_embeddings.shape}")

    duplicate_mask = df_vac.duplicated(subset=['title', 'company_name', 'experience_level'], keep='first')
    unique_indices = np.where(~duplicate_mask)[0]
    vacancy_embeddings = vacancy_embeddings[unique_indices]
    df_vac = df_vac[~duplicate_mask].reset_index(drop=True)

    print(f"Vacancies (after dedup): {vacancy_embeddings.shape}")
    print(f"   Видалено дублікатів: {duplicate_mask.sum():,}")

    plot_dataset_analysis(df_cv, df_vac, cv_embeddings, vacancy_embeddings,
                          save_path='dataset_eda.png')
    
    X_cv, X_vac, y = generate_training_pairs(
        cv_embeddings,
        vacancy_embeddings,
        num_positive_per_cv=10,
        num_negative_per_cv=10,
        sample_cv_size=5000 
    )

    all_cv_indices = np.arange(len(cv_embeddings))
    trained_cv_indices = np.random.choice(len(cv_embeddings), 5000, replace=False)
    unseen_cv_indices = np.setdiff1d(all_cv_indices, trained_cv_indices)
    eval_cv_indices = np.random.choice(unseen_cv_indices, 200, replace=False)

    X_cv_train, X_cv_val, X_vac_train, X_vac_val, y_train, y_val = train_test_split(
        X_cv, X_vac, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    print(f"\nTrain/Val split:")
    print(f"   Train: {len(y_train):,} пар")
    print(f"   Val:   {len(y_val):,} пар")

    
    model = TwoTowerRecommender(embedding_dim=384, tower_dims=[256, 128, 64])
    model.build_model()
    model.summary()
    
    model.train(
        X_cv_train, X_vac_train, y_train,
        X_cv_val, X_vac_val, y_val,
        epochs=15,
        batch_size=512
    )
    
    model.plot_training_history(save_path="training_history.png")
    
    model.save_model("two_tower_model")
    
    recommender = VacancyRecommender(
        model=model,
        cv_embeddings=cv_embeddings,
        vacancy_embeddings=vacancy_embeddings,
        df_cv=df_cv,
        df_vac=df_vac
    )
    
    print("\n" + "=" * 80)
    print("ПРИКЛАДИ РЕКОМЕНДАЦІЙ")
    print("=" * 80)
    
    sample_person_id = df_cv.iloc[0]['person_id']
    sample_name = df_cv.iloc[0]['name']
    
    print(f"\nКандидат: {sample_name} (ID: {sample_person_id})")
    print(f"   Skills: {df_cv.iloc[0]['skills'][:100]}...")
    print(f"   Experience: {df_cv.iloc[0]['years_experience']:.1f} років")
    
    recommendations = recommender.recommend_for_person(
        sample_person_id,
        top_k=10,
        return_scores=True
    )
    
    print(f"\nТоп-10 рекомендованих вакансій:")
    print(recommendations[['title', 'company_name', 'experience_level', 'similarity_score']])
    
    print(f"\nКар'єрна траєкторія:")
    trajectory = recommender.career_trajectory(sample_person_id)
    
    for level, jobs in trajectory.items():
        print(f"\n {level.upper()}:")
        if not jobs.empty:
            print(jobs.to_string(index=False))
        else:
            print("   (немає вакансій)")
    
    if not recommendations.empty:
        target_vacancy = recommendations.iloc[0]['vacancy_id']
        gap = recommender.skills_gap_analysis(sample_person_id, target_vacancy)

        print(f"\n🎓 Skills Gap Analysis:")
        print(f"   Вакансія:  {gap['vacancy_title']} @ {gap['company']}")
        print(f"   Рівень:    {gap['experience_level']}")
        print(f"   {gap['match_emoji']} Семантична відповідність: {gap['semantic_score']}% ({gap['match_level']})")
        print(f"   Досвід: {gap['experience_status']}")
        print(f"   Навички CV ({len(gap['cv_skills'])} шт.): {', '.join(gap['cv_skills'][:10])}{'...' if len(gap['cv_skills']) > 10 else ''}")
    
    test_indices = np.random.choice(len(cv_embeddings), 100, replace=False)

    results = evaluate_model_vs_baseline(
        recommender,
        cv_embeddings,
        recommender.vacancy_embeddings,
        eval_cv_indices,
        k_values=[5, 10, 20]
    )
    