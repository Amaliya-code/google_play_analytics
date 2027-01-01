from types import SimpleNamespace

from django.test import SimpleTestCase
import pandas as pd

from datasets.models import AnalysisConfig
from insights.services import evaluate_analytical_questions, generate_insights


class RatingInsightTests(SimpleTestCase):
    def test_category_rating_uses_mean_and_excludes_invalid_values(self):
        df = pd.DataFrame({
            'Category': ['A', 'A', 'B', 'B', 'C'],
            'Rating': [5.0, 4.0, 3.0, 1.0, 20.0],
            'Reviews': [10, 20, 100, 300, 50],
        })
        config = AnalysisConfig(
            primary_metric='Rating',
            category_column='Category',
            secondary_metric='Reviews',
        )

        findings = generate_insights(df, config)
        category_finding = next(
            item for item in findings
            if 'Rata-rata Rating' in item['title']
        )

        self.assertIn('A', category_finding['explanation'])
        self.assertIn('4.50', category_finding['explanation'])
        self.assertIn('B', category_finding['explanation'])
        self.assertIn('2', category_finding['explanation'])
        self.assertNotIn('9.00', category_finding['explanation'])
        self.assertIn('1–5', category_finding['interpretation'])
        self.assertIn('A', category_finding['recommendation'])
        self.assertIn('B', category_finding['recommendation'])
        self.assertNotIn('menyebabkan', category_finding['recommendation'])

    def test_empty_filtered_data_returns_no_finding(self):
        df = pd.DataFrame(columns=['Category', 'Rating', 'Last Updated'])
        config = AnalysisConfig(
            primary_metric='Rating',
            category_column='Category',
            date_column='Last Updated',
        )

        self.assertEqual(generate_insights(df, config), [])

    def test_period_highest_and_lowest_use_all_available_period_means(self):
        df = pd.DataFrame({
            'Category': ['A', 'A', 'A', 'A'],
            'Rating': [5.0, 1.0, 4.0, 2.0],
            'Reviews': [10, 20, 30, 40],
            'Last Updated': pd.to_datetime([
                '2026-01-01', '2026-01-02',
                '2026-02-01', '2026-02-02',
            ]),
        })
        config = AnalysisConfig(
            primary_metric='Rating',
            secondary_metric='Reviews',
            category_column='Category',
            date_column='Last Updated',
        )

        findings = generate_insights(df, config)
        trend = next(item for item in findings if 'Antarperiode' in item['title'])

        self.assertIn('2026-01-01', trend['supporting_metric'])
        self.assertIn('2026-01-02', trend['supporting_metric'])
        self.assertIn('-60.0%', trend['explanation'])

    def test_generates_four_filter_aware_findings(self):
        df = pd.DataFrame({
            'App': ['A', 'A', 'B', 'C', 'D', 'E'],
            'Category': ['Tools', 'Tools', 'Game', 'Game', 'Social', 'Social'],
            'Rating': [5.0, 4.0, 3.0, 2.0, 4.5, 3.5],
            'Reviews': [100, 200, 300, 400, 500, 600],
            'Last Updated': pd.to_datetime([
                '2026-01-01', '2026-01-15', '2026-02-01', '2026-02-15',
                '2026-03-01', '2026-03-15',
            ]),
        })
        config = AnalysisConfig(
            primary_metric='Rating',
            secondary_metric='Reviews',
            category_column='Category',
            date_column='Last Updated',
        )

        findings = generate_insights(df, config)

        self.assertEqual(len(findings), 4)
        titles = ' '.join(item['title'] for item in findings)
        self.assertIn('Rating Antarperiode', titles)
        self.assertIn('Rata-rata Rating AntarKategori', titles)
        self.assertIn('Distribusi dan Anomali Rating', titles)
        self.assertIn('Rating dan Reviews', titles)


class AnalyticalQuestionTests(SimpleTestCase):
    def _question(self, order, text, analysis_type, targets):
        question = SimpleNamespace(
            pk=order,
            order=order,
            question_text=text,
            analysis_type=analysis_type,
            target_columns=targets,
        )
        question.get_analysis_type_display = lambda: analysis_type
        return question

    def _evaluate(self, df, config, questions):
        bu = SimpleNamespace(
            questions=SimpleNamespace(all=lambda: questions),
        )
        return evaluate_analytical_questions(df, bu, config)

    def test_p1_category_rating_includes_means_and_app_counts(self):
        df = pd.DataFrame({
            'Category': ['A', 'A', 'B', 'B', 'C'],
            'Rating': [5.0, 3.0, 2.0, 1.0, 20.0],
            'App': ['App1', 'App2', 'App3', 'App4', 'App5'],
        })
        config = AnalysisConfig(primary_metric='Rating', category_column='Category')
        question = self._question(
            1,
            'Kelompok Category mana yang menunjukkan Rating tertinggi dan terendah?',
            'category_top',
            ['Category', 'Rating', 'App'],
        )

        result = self._evaluate(df, config, [question])[0]

        self.assertIn('"A"', result['answer_summary'])
        self.assertIn('4', result['answer_summary'])
        self.assertIn('"B"', result['answer_summary'])
        self.assertIn('1.50', result['answer_summary'])
        self.assertIn('Selisih rata-rata', result['answer_summary'])
        self.assertIn('aplikasi valid', result['answer_summary'])
        self.assertIn('Pola perbandingan', result['insight_text'])
        self.assertIn('Prioritaskan peninjauan', result['recommendation_text'])

    def test_p2_rating_statistics_include_iqr_and_outliers(self):
        df = pd.DataFrame({'Rating': [1.0, 2.0, 3.0, 4.0, 5.0, 20.0]})
        config = AnalysisConfig(primary_metric='Rating')
        question = self._question(
            2,
            'Bagaimana distribusi nilai serta keberadaan outlier pada variabel Rating?',
            'anomaly',
            ['Rating'],
        )

        result = self._evaluate(df, config, [question])[0]

        for label in ('Mean Rating', 'median', 'Q1', 'Q3', 'IQR', 'batas bawah IQR', 'batas atas IQR', 'outlier'):
            self.assertIn(label, result['answer_summary'])
        self.assertIn('Mean Rating = 3', result['answer_summary'])
        self.assertIn('IQR = 2', result['answer_summary'])
        self.assertIn('batas bawah IQR = -1', result['answer_summary'])
        self.assertIn('batas atas IQR = 7', result['answer_summary'])
        self.assertIn('0 outlier', result['answer_summary'])

    def test_p3_app_distribution_does_not_use_rating_statistics(self):
        df = pd.DataFrame({
            'App': ['App1', 'App1', 'App2', 'App3', 'App4'],
            'Category': ['Tools', 'Tools', 'Tools', 'Game', 'Game'],
            'Rating': [4.0, 4.5, 3.0, 5.0, 2.0],
        })
        config = AnalysisConfig(primary_metric='Rating', category_column='Category')
        question = self._question(
            3,
            'Bagaimana distribusi dan variasi nilai pada kolom App?',
            'distribution',
            ['App', 'Category'],
        )

        result = self._evaluate(df, config, [question])[0]

        self.assertIn('5 total record aplikasi', result['answer_summary'])
        self.assertIn('4 aplikasi unik', result['answer_summary'])
        self.assertIn('1 kemunculan berulang setelah kemunculan pertama', result['answer_summary'])
        self.assertIn('1 nama aplikasi yang memiliki kemunculan berulang', result['answer_summary'])
        self.assertIn('App1', result['answer_summary'])
        self.assertIn('Distribusi jumlah aplikasi unik', result['answer_summary'])
        self.assertNotIn('median Rating', result['answer_summary'])

    def test_rating_reviews_correlation_uses_valid_pairs_only(self):
        df = pd.DataFrame({
            'Rating': [1.0, 2.0, 3.0, 4.0, 20.0, None],
            'Reviews': [10, 20, 30, 40, 50, 60],
        })
        config = AnalysisConfig(primary_metric='Rating', secondary_metric='Reviews')

        findings = generate_insights(df, config)
        correlation = next(
            item for item in findings
            if item['title'] == 'Keterkaitan Rating dan Reviews'
        )

        self.assertIn('4 pasangan numerik valid', correlation['supporting_metric'])
        self.assertIn('r =', correlation['explanation'])
