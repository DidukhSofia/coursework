import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


def plot_dataset_analysis(df_cv: pd.DataFrame,
                          df_vac: pd.DataFrame,
                          cv_embeddings: np.ndarray,
                          vacancy_embeddings: np.ndarray,
                          save_path: str = 'dataset_eda.png'):


    plt.rcdefaults()

    fig1, ax1 = plt.subplots(figsize=(7, 6))
    fig1.suptitle('1. Рівні досвіду у Вакансіях', fontsize=14, fontweight='bold')

    vac_levels = df_vac['experience_level'].str.lower().fillna('other')
    vac_level_counts = vac_levels.value_counts()

    wedges, texts, autotexts = ax1.pie(
        vac_level_counts.values,
        labels=None,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.78,
        wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2)
    )
    ax1.legend(
        wedges,
        [f"{l.capitalize()} ({c:,})" for l, c in zip(vac_level_counts.index, vac_level_counts.values)],
        loc='lower center', bbox_to_anchor=(0.5, -0.12),
        ncol=3, fontsize=9
    )
    plt.tight_layout()
    plt.show()

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    fig2.suptitle('2. Розподіл кількості позицій у CV', fontsize=14, fontweight='bold')

    pos = df_cv['positions_count'].dropna().clip(0, 20)
    counts_pos = pos.value_counts().sort_index()

    ax2.bar(counts_pos.index.astype(int), counts_pos.values,
            edgecolor='white', linewidth=1.0, width=0.7)
    ax2.axvline(pos.mean(), color='red', linestyle='--',
                linewidth=1.8, label=f'Середнє: {pos.mean():.1f}')
    ax2.set_xlabel('Кількість позицій', fontsize=11)
    ax2.set_ylabel('Кількість кандидатів', fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.show()

    fig3, ax3 = plt.subplots(figsize=(9, 5))
    fig3.suptitle('3. Розподіл років досвіду (CV)', fontsize=14, fontweight='bold')
 
    if 'years_experience' in df_cv.columns:
        exp = df_cv['years_experience'].dropna().clip(0, 30)
        ax3.hist(exp, bins=30, edgecolor='white', linewidth=0.5, alpha=0.75)
 
        ax3.axvline(exp.mean(), color='red', linestyle='--', linewidth=1.8,
                    label=f'Середнє: {exp.mean():.1f} р.')
        ax3.axvline(exp.median(), color='orange', linestyle=':', linewidth=1.8,
                    label=f'Медіана: {exp.median():.1f} р.')
        ax3.set_xlabel('Роки досвіду', fontsize=11)
        ax3.set_ylabel('Кількість кандидатів', fontsize=11)
        ax3.legend(fontsize=9)
    else:
        ax3.text(0.5, 0.5, 'Колонка years_experience не знайдена',
                 ha='center', va='center', transform=ax3.transAxes)
 
    ax3.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.show()

    fig4, ax4 = plt.subplots(figsize=(9, 7))
    fig4.suptitle('4. Топ-15 компаній за кількістю вакансій', fontsize=14, fontweight='bold')

    top_companies = df_vac['company_name'].value_counts().head(15)
    ax4.barh(top_companies.index[::-1], top_companies.values[::-1],
             edgecolor='white', linewidth=1)
    for i, val in enumerate(top_companies.values[::-1]):
        ax4.text(val + max(top_companies.values) * 0.01, i,
                 f'{val:,}', va='center', fontsize=8)
    ax4.set_xlabel('Кількість вакансій', fontsize=11)
    ax4.grid(axis='x', alpha=0.4)
    plt.tight_layout()
    plt.show()

    fig5, ax5 = plt.subplots(figsize=(10, 5))
    fig5.suptitle('5. Топ-12 локацій кандидатів (CV)', fontsize=14, fontweight='bold')

    if 'location' in df_cv.columns:
        top_locs = df_cv['location'].fillna('Невідомо').value_counts().head(12)
        ax5.bar(top_locs.index, top_locs.values, edgecolor='white', linewidth=1.0, width=0.65)
        for bar, val in zip(ax5.patches, top_locs.values):
            ax5.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max(top_locs.values) * 0.01,
                     f'{val:,}', ha='center', va='bottom', fontsize=8)
        ax5.set_xlabel('Локація', fontsize=11)
        ax5.set_ylabel('Кількість кандидатів', fontsize=11)
        ax5.tick_params(axis='x', rotation=35)
    else:
        ax5.text(0.5, 0.5, 'Колонка location не знайдена у df_cv',
                 ha='center', va='center', transform=ax5.transAxes)

    ax5.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.show()

    fig6, ax6 = plt.subplots(figsize=(9, 5))
    fig6.suptitle('6. Розподіл Cosine Similarity', fontsize=14, fontweight='bold')

    n_sample = min(300, len(cv_embeddings), len(vacancy_embeddings))
    rng = np.random.default_rng(42)
    cv_sample_idx  = rng.choice(len(cv_embeddings), n_sample, replace=False)
    vac_sample_idx = rng.choice(len(vacancy_embeddings), n_sample, replace=False)

    cv_s  = cv_embeddings[cv_sample_idx]
    vac_s = vacancy_embeddings[vac_sample_idx]

    sim_cc = cosine_similarity(cv_s)
    triu_cc = sim_cc[np.triu_indices(n_sample, k=1)]
    sim_cv_vals = cosine_similarity(cv_s, vac_s).ravel()

    from scipy.stats import gaussian_kde
    for data, label, color in [
        (triu_cc,     'CV ↔ CV',       'steelblue'),
        (sim_cv_vals, 'CV ↔ Vacancy',  'tomato'),
    ]:
        kde = gaussian_kde(data, bw_method=0.15)
        x = np.linspace(-0.2, 1.0, 400)
        ax6.fill_between(x, kde(x), alpha=0.25, color=color)
        ax6.plot(x, kde(x), color=color, linewidth=2, label=label)
        ax6.axvline(data.mean(), color=color, linestyle='--', linewidth=1.2, alpha=0.8)

    ax6.set_xlim(-0.15, 1.0)
    ax6.set_xlabel('Cosine Similarity', fontsize=11)
    ax6.set_ylabel('Щільність', fontsize=11)
    ax6.legend(fontsize=10)
    ax6.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.show()

    fig7, ax7 = plt.subplots(figsize=(8, 6))
    fig7.suptitle('7. PCA: 2D-проєкція Embeddings', fontsize=14, fontweight='bold')

    pca_sample = min(500, len(cv_embeddings), len(vacancy_embeddings))
    cv_pca_idx  = rng.choice(len(cv_embeddings), pca_sample, replace=False)
    vac_pca_idx = rng.choice(len(vacancy_embeddings), pca_sample, replace=False)

    combined = np.vstack([cv_embeddings[cv_pca_idx], vacancy_embeddings[vac_pca_idx]])
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(combined)

    cv_proj  = proj[:pca_sample]
    vac_proj = proj[pca_sample:]

    ax7.scatter(cv_proj[:, 0],  cv_proj[:, 1],
                alpha=0.35, s=12, label='CV', rasterized=True)
    ax7.scatter(vac_proj[:, 0], vac_proj[:, 1],
                alpha=0.35, s=12, label='Vacancy', marker='^', rasterized=True)

    var = pca.explained_variance_ratio_
    ax7.set_xlabel(f'PC1 ({var[0]*100:.1f}% var)', fontsize=10)
    ax7.set_ylabel(f'PC2 ({var[1]*100:.1f}% var)', fontsize=10)
    ax7.legend(fontsize=10)
    ax7.grid(alpha=0.4)
    plt.tight_layout()
    plt.show()

    fig8, ax8 = plt.subplots(figsize=(9, 7))
    fig8.suptitle('8. Топ-20 слів у навичках (CV skills + abilities)',
                  fontsize=14, fontweight='bold')

    import re
    from collections import Counter

    stopwords = {
        'and', 'or', 'the', 'a', 'of', 'in', 'to', 'for', 'with', 'та', 'або',
        'для', 'з', 'на', 'що', 'як', 'від', 'is', 'are', 'be', 'have', 'has',
        'you', 'we', 'our', 'your', 'not', 'will', 'can', 'work', 'working',
        'experience', 'knowledge', 'ability', 'skills', 'skill', 'team', 'good',
        'using', 'use', 'used', 'well', 'strong', 'etc', 'other', 'including',
    }

    cv_text_parts = []
    for col in ['skills', 'abilities']:
        if col in df_cv.columns:
            cv_text_parts.append(df_cv[col].dropna().astype(str))

    if cv_text_parts:
        all_cv_text = ' '.join(pd.concat(cv_text_parts).tolist()).lower()
        tokens = re.findall(r'\b[a-z][a-z0-9+#.]{1,}\b', all_cv_text)
        tokens = [t for t in tokens if t not in stopwords and len(t) > 2]
        freq = Counter(tokens).most_common(20)

        words  = [w for w, _ in freq][::-1]
        counts = [c for _, c in freq][::-1]

        ax8.barh(words, counts, edgecolor='white', linewidth=0.8)
        for i, c in enumerate(counts):
            ax8.text(c + max(counts) * 0.01, i, f'{c:,}', va='center', fontsize=8)
        ax8.set_xlabel('Частота', fontsize=11)
        ax8.grid(axis='x', alpha=0.4)
    else:
        ax8.text(0.5, 0.5, 'Колонки skills/abilities не знайдені у df_cv',
                 ha='center', va='center', transform=ax8.transAxes)

    plt.tight_layout()
    plt.show()