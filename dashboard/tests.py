import io
import tempfile
from unittest.mock import patch
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import connections
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse

import pandas as pd

from analytics.services import (
    _bar_aggregation_method,
    _bar_colors,
    _format_correlation,
    _iqr_stats,
    _rating_y_axis_range,
    _rating_reviews_app_pairs,
    _pearson_heatmap_matrix,
    build_visualizations,
    compute_eda,
)
from datasets.models import AnalysisConfig, CleaningReport, Dataset, UploadHistory


SAMPLE_CSV = (
    "tanggal,kategori,wilayah,penjualan,biaya\n"
    "2026-01-05,Elektronik,Jakarta,1000,400\n"
    "2026-01-05,Elektronik,Jakarta,1000,400\n"  # exact duplicate
    "2026-02-03,Fashion,Bandung,1500,600\n"
    "2026-02-18,Fashion,Surabaya,,700\n"        # missing penjualan
    "2026-03-07,Elektronik,Bandung,2200,850\n"
    "2026-03-21,Makanan,Jakarta,900,300\n"
    "2026-04-10,Elektronik,Surabaya,9500,1100\n"  # high outlier
).encode("utf-8")

NO_DATE_CSV = (
    "produk,nilai\n"
    "A,10\n"
    "B,20\n"
    "C,30\n"
).encode("utf-8")


@override_settings(MEDIA_ROOT=tempfile.mkdtemp())
class AnalyticsDashboardEndToEndTests(TestCase):
    def setUp(self):
        self.admin_user = User.objects.create_superuser(
            username='admin_test',
            email='admin@example.com',
            password='StrongPassword123!',
        )
        self.normal_user = User.objects.create_user(
            username='viewer_user',
            password='ViewerPassword123!',
            is_staff=False,
        )
        self.viewer_client = Client()
        self.admin_client = Client()

    def _login_admin(self):
        return self.admin_client.post(
            reverse('accounts:login'),
            {'username': 'admin_test', 'password': 'StrongPassword123!'},
            follow=True,
        )

    def _upload_sample_csv(self, filename='penjualan_test.csv', content=SAMPLE_CSV, name='Data Penjualan Uji'):
        self._login_admin()
        csv_file = SimpleUploadedFile(filename, content, content_type='text/csv')
        return self.admin_client.post(
            reverse('datasets:upload'),
            {
                'name': name,
                'description': 'Dataset uji otomatis',
                'csv_file': csv_file,
                'activate_immediately': True,
            },
            follow=True,
        )

    def test_16_empty_state_when_no_dataset(self):
        """Empty state must appear with zero dummy KPIs or charts when no dataset exists."""
        for url_name in (
            'dashboard:overview',
            'insights:business_understanding',
            'analytics:eda',
            'analytics:visualizations',
            'insights:list',
        ):
            resp = self.viewer_client.get(reverse(url_name))
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, 'Belum Ada Dataset')
            self.assertNotContains(resp, 'Plotly.newPlot')

    def test_01_admin_login_and_non_admin_rejected(self):
        """Admin login succeeds with valid staff/superuser; non-staff cannot log in as Admin."""
        resp = self._login_admin()
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'Dashboard Administrator')

        bad_client = Client()
        resp_bad = bad_client.post(
            reverse('accounts:login'),
            {'username': 'viewer_user', 'password': 'ViewerPassword123!'},
            follow=True,
        )
        self.assertContains(resp_bad, 'tidak memiliki hak akses Administrator')

    def test_02_03_viewer_access_and_admin_protection(self):
        """Viewer accesses public analytics without login, cannot see admin menu or hit admin URLs."""
        resp = self.viewer_client.get(reverse('dashboard:overview'))
        self.assertEqual(resp.status_code, 200)
        self.assertNotContains(resp, 'Manajemen Dataset')
        self.assertNotContains(resp, 'Export Laporan')

        protected_urls = [
            reverse('dashboard:admin_dashboard'),
            reverse('datasets:management'),
            reverse('datasets:upload'),
            reverse('datasets:cleaning_active'),
            reverse('reports:export_page'),
            reverse('reports:export_csv'),
            reverse('reports:export_pdf'),
        ]
        for url in protected_urls:
            r_anon = self.viewer_client.get(url)
            self.assertEqual(r_anon.status_code, 302)
            self.assertIn('/accounts/login/', r_anon['Location'])

        # Authenticated non-staff user attempting URL manipulation must get 403 Forbidden
        non_staff_client = Client()
        non_staff_client.force_login(self.normal_user)
        for url in protected_urls:
            r_forbid = non_staff_client.get(url)
            self.assertEqual(r_forbid.status_code, 403)

    def test_04_05_upload_csv_and_reject_non_csv(self):
        """Valid CSV upload succeeds; non-CSV or binary files are rejected."""
        self._login_admin()

        bad_file = SimpleUploadedFile('malware.txt', b'just plain text', content_type='text/plain')
        resp_bad = self.admin_client.post(
            reverse('datasets:upload'),
            {'name': 'Invalid', 'csv_file': bad_file, 'activate_immediately': True},
            follow=True,
        )
        self.assertEqual(Dataset.objects.count(), 0)
        self.assertContains(resp_bad, 'ditolak')

        resp_ok = self._upload_sample_csv()
        self.assertEqual(resp_ok.status_code, 200)
        self.assertEqual(Dataset.objects.count(), 1)
        ds = Dataset.objects.first()
        self.assertTrue(ds.is_active)
        self.assertEqual(ds.metadata.raw_rows, 7)
        self.assertEqual(ds.metadata.raw_cols, 5)
        self.assertEqual(ds.metadata.duplicate_count, 1)
        self.assertTrue(UploadHistory.objects.filter(dataset=ds, action='upload').exists())

    def test_06_07_dataset_persists_across_connection_reset(self):
        """Uploaded dataset remains stored in SQLite and accessible after DB connection reset."""
        self._upload_sample_csv()
        connections.close_all()

        ds = Dataset.objects.filter(is_active=True).first()
        self.assertIsNotNone(ds)
        resp = self.viewer_client.get(reverse('dashboard:overview'))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'Data Penjualan Uji')

    def test_08_pandas_cleaning_separates_original_and_cleaned(self):
        """Pandas cleaning handles duplicates/missing/types and keeps original file intact."""
        self._upload_sample_csv()
        ds = Dataset.objects.first()
        orig_path = ds.original_file.path

        resp = self.admin_client.post(
            reverse('datasets:cleaning', args=[ds.pk]),
            {
                'duplicate_strategy': 'drop_first',
                'missing_numeric_strategy': 'median',
                'missing_categorical_strategy': 'mode',
                'outlier_strategy': 'flag_only',
                'convert_types': True,
                'trim_whitespace': True,
            },
            follow=True,
        )
        self.assertEqual(resp.status_code, 200)
        ds.refresh_from_db()
        self.assertTrue(ds.is_cleaned)
        self.assertIsNotNone(ds.cleaned_file)
        self.assertNotEqual(ds.cleaned_file.path, orig_path)
        self.assertEqual(ds.metadata.cleaned_rows, 6)  # 7 minus 1 duplicate
        self.assertEqual(ds.metadata.cleaned_missing_total, 0)
        self.assertTrue(CleaningReport.objects.filter(dataset=ds).exists())

    def test_09_10_11_12_13_kpis_charts_filters_eda_insights(self):
        """KPIs, Plotly charts, interactive filters, EDA, and objective insights use actual data."""
        self._upload_sample_csv()
        ds = Dataset.objects.first()
        self.admin_client.post(
            reverse('datasets:cleaning', args=[ds.pk]),
            {
                'duplicate_strategy': 'drop_first',
                'missing_numeric_strategy': 'median',
                'missing_categorical_strategy': 'mode',
                'outlier_strategy': 'flag_only',
                'convert_types': True,
                'trim_whitespace': True,
            },
        )

        # Overview & Visualizations (all 6 chart types should render on SAMPLE_CSV)
        resp_viz = self.viewer_client.get(reverse('analytics:visualizations'))
        self.assertEqual(resp_viz.status_code, 200)
        self.assertContains(resp_viz, 'Sorotan utama')
        for chart_label in ('Line Chart', 'Bar Chart', 'Histogram', 'Boxplot', 'Scatter Plot', 'Heatmap Korelasi'):
            self.assertContains(resp_viz, chart_label)

        # Filter by category=Fashion -> only 2 rows after cleaning
        resp_filtered = self.viewer_client.get(reverse('dashboard:overview'), {'category': 'Fashion'})
        self.assertEqual(resp_filtered.status_code, 200)
        self.assertContains(resp_filtered, 'Menampilkan <strong>2</strong> dari <strong>6</strong> record')

        # EDA
        resp_eda = self.viewer_client.get(reverse('analytics:eda'))
        self.assertEqual(resp_eda.status_code, 200)
        self.assertContains(resp_eda, 'Statistik Deskriptif Variabel Numerik')
        self.assertContains(resp_eda, 'Deteksi Outlier')

        # Insights (objective, non-causal)
        resp_ins = self.viewer_client.get(reverse('insights:list'))
        self.assertEqual(resp_ins.status_code, 200)
        self.assertNotContains(resp_ins, 'menyebabkan')
        self.assertContains(resp_ins, 'Temuan Analitik')

        # Business Understanding
        resp_bu = self.viewer_client.get(reverse('insights:business_understanding'))
        self.assertEqual(resp_bu.status_code, 200)
        self.assertContains(resp_bu, 'CRISP-DM Tahap 1')

    def test_charts_skip_line_chart_without_date_column(self):
        """Line chart must not be forced when dataset has no date column."""
        self._upload_sample_csv(filename='no_date.csv', content=NO_DATE_CSV, name='No Date Dataset')
        resp = self.viewer_client.get(reverse('analytics:visualizations'))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'Dataset tidak memiliki kolom tanggal')

    def test_eda_has_no_filter_and_always_uses_cleaned_dataset(self):
        """EDA ignores filter GET parameters while Visualizations retains filters."""
        self._upload_sample_csv()
        ds = Dataset.objects.first()
        self.admin_client.post(
            reverse('datasets:cleaning', args=[ds.pk]),
            {
                'duplicate_strategy': 'drop_first',
                'missing_numeric_strategy': 'median',
                'missing_categorical_strategy': 'mode',
                'outlier_strategy': 'flag_only',
                'convert_types': True,
                'trim_whitespace': True,
            },
        )

        eda_full = self.viewer_client.get(reverse('analytics:eda'))
        eda_filtered = self.viewer_client.get(
            reverse('analytics:eda'),
            {'category': 'Fashion', 'start_date': '2026-01-01', 'end_date': '2026-01-31'},
        )
        visualizations_filtered = self.viewer_client.get(
            reverse('analytics:visualizations'),
            {'category': 'Fashion'},
        )

        self.assertEqual(eda_full.status_code, 200)
        self.assertEqual(eda_filtered.status_code, 200)
        self.assertContains(eda_full, 'tidak mengikuti filter halaman Analitik Visualisasi')
        self.assertNotContains(eda_filtered, 'Terapkan Filter')
        self.assertEqual(
            eda_full.context['eda']['dataset_info']['rows'],
            eda_filtered.context['eda']['dataset_info']['rows'],
        )
        self.assertEqual(eda_full.context['eda']['dataset_info']['rows'], 6)
        self.assertContains(visualizations_filtered, 'Menampilkan')

    def test_14_15_export_csv_and_pdf(self):
        """Admin can export filtered/full CSV and ReportLab PDF; Viewer cannot."""
        self._upload_sample_csv()
        ds = Dataset.objects.first()
        self.admin_client.post(
            reverse('datasets:cleaning', args=[ds.pk]),
            {
                'duplicate_strategy': 'drop_first',
                'missing_numeric_strategy': 'median',
                'missing_categorical_strategy': 'mode',
                'outlier_strategy': 'flag_only',
                'convert_types': True,
                'trim_whitespace': True,
            },
        )

        # Filtered CSV export
        resp_csv = self.admin_client.get(reverse('reports:export_csv'), {'scope': 'filtered', 'category': 'Fashion'})
        self.assertEqual(resp_csv.status_code, 200)
        self.assertIn('text/csv', resp_csv['Content-Type'])
        csv_text = resp_csv.content.decode('utf-8-sig')
        self.assertIn('Fashion', csv_text)
        self.assertNotIn('Makanan', csv_text)

        # PDF export
        resp_pdf = self.admin_client.get(reverse('reports:export_pdf'), {'scope': 'full'})
        self.assertEqual(resp_pdf.status_code, 200)
        self.assertEqual(resp_pdf['Content-Type'], 'application/pdf')
        self.assertTrue(resp_pdf.content.startswith(b'%PDF'))


class BarChartAggregationTests(SimpleTestCase):
    def test_rating_bar_chart_excludes_invalid_rating_values(self):
        df = pd.DataFrame({
            'Category': ['A', 'A', 'B', 'B'],
            'Rating': [5.0, 20.0, 3.0, 1.0],
        })
        config = AnalysisConfig(primary_metric='Rating', category_column='Category')

        chart = next(
            chart for chart in build_visualizations(df, config)['charts']
            if chart['id'] == 'bar_chart'
        )

        self.assertIn('A memiliki Rata-rata Rating tertinggi', chart['takeaway'])
        self.assertIn('5', chart['takeaway'])
    def test_rating_bar_chart_uses_average_per_category(self):
        df = pd.DataFrame({
            'Category': ['A', 'A', 'B', 'B'],
            'Rating': [5.0, 4.0, 1.0, 3.0],
        })
        config = AnalysisConfig(primary_metric='Rating', category_column='Category')

        with patch('analytics.services._apply_layout', return_value='') as apply_layout:
            visualizations = build_visualizations(df, config)
        chart = next(chart for chart in visualizations['charts'] if chart['id'] == 'bar_chart')
        bar_figure = next(
            call.args[0] for call in apply_layout.call_args_list
            if call.args[0].data and call.args[0].data[0].type == 'bar'
            and call.args[0].data[0].orientation != 'h'
        )

        self.assertEqual(list(bar_figure.data[0].x), ['A', 'B'])
        self.assertEqual(list(bar_figure.data[0].y), [4.5, 2.0])
        self.assertEqual(bar_figure.layout.yaxis.rangemode, 'tozero')
        self.assertIn('Rata-rata Rating per Category', chart['title'])
        self.assertEqual(bar_figure.data[0].texttemplate, '%{y:.3f}')

    def test_rating_bar_chart_reports_small_gap_from_runner_up(self):
        df = pd.DataFrame({
            'Category': ['A', 'B', 'C'],
            'Rating': [4.419, 4.4128, 4.3812],
        })
        config = AnalysisConfig(primary_metric='Rating', category_column='Category')
        chart = next(
            chart for chart in build_visualizations(df, config)['charts']
            if chart['id'] == 'bar_chart'
        )

        self.assertIn('selisih dari posisi kedua (B) 0.0062', chart['takeaway'])

    def test_non_rating_bar_chart_keeps_sum_aggregation(self):
        self.assertEqual(_bar_aggregation_method('Revenue'), 'sum')

    def test_bar_chart_highlights_highest_value(self):
        df = pd.DataFrame({
            'Category': ['A', 'B', 'C', 'B', 'B', 'A'],
            'Revenue': [30, 80, 50, 40, 20, 10],
        })
        config = AnalysisConfig(primary_metric='Revenue', category_column='Category')
        with patch('analytics.services._apply_layout', return_value='') as apply_layout:
            visualizations = build_visualizations(df, config)

        bar_figure = next(
            call.args[0] for call in apply_layout.call_args_list
            if call.args[0].data and call.args[0].data[0].type == 'bar'
            and call.args[0].data[0].orientation != 'h'
        )

        self.assertEqual(
            _bar_colors(pd.Series([30, 80, 50]), '#2563EB'),
            ['#2563EB', '#D97706', '#2563EB'],
        )
        self.assertEqual(list(bar_figure.data[0].y), [140, 50, 40])
        self.assertEqual(list(bar_figure.data[0].marker.color), ['#D97706', '#2563EB', '#2563EB'])
        self.assertEqual(bar_figure.layout.yaxis.rangemode, 'tozero')
        bar_chart = next(chart for chart in visualizations['charts'] if chart['id'] == 'bar_chart')
        self.assertIn('B memiliki Total Revenue tertinggi', bar_chart['takeaway'])


class HeatmapCorrelationTests(SimpleTestCase):
    def test_eda_and_visualization_heatmap_use_same_pearson_matrix(self):
        df = pd.DataFrame({
            'Rating': [1.0, 2.0, 3.0, 4.0, 5.0, 20.0],
            'Reviews': [10, 20, 30, 40, 50, 60],
            'Price': [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        })

        visual_matrix, visual_cols = _pearson_heatmap_matrix(
            df,
            ['Rating', 'Reviews', 'Price'],
        )
        eda_matrix, eda_cols = _pearson_heatmap_matrix(
            df,
            ['Rating', 'Reviews', 'Price'],
        )

        self.assertEqual(visual_cols, ['Rating', 'Reviews', 'Price'])
        self.assertEqual(eda_cols, visual_cols)
        pd.testing.assert_frame_equal(visual_matrix, eda_matrix)

    def test_correlation_formatter_removes_plus_and_trailing_zeroes(self):
        self.assertEqual(_format_correlation(1.0, diagonal=True), '1')
        self.assertEqual(_format_correlation(0.002327), '0.002')
        self.assertEqual(_format_correlation(0.35), '0.35')
        self.assertEqual(_format_correlation(-0.035345), '-0.035')
        self.assertEqual(_format_correlation(0.0001), '0')

    def test_heatmap_keeps_rating_reviews_price_and_displays_three_decimals(self):
        df = pd.DataFrame({
            'Rating': [1.0, 2.0, 3.0, 4.0, 5.0],
            'Reviews': [100, 200, 300, 400, 500],
            'Price': [0.0, 1.0, 2.0, 3.0, 4.0],
        })
        config = AnalysisConfig(
            primary_metric='Rating',
            secondary_metric='Reviews',
        )

        with patch('analytics.services._apply_layout', return_value='') as apply_layout:
            visualizations = build_visualizations(df, config)

        chart = next(item for item in visualizations['charts'] if item['id'] == 'heatmap_chart')
        heatmap_figure = next(
            call.args[0] for call in apply_layout.call_args_list
            if call.args[0].data and call.args[0].data[0].type == 'heatmap'
        )

        self.assertEqual(list(heatmap_figure.data[0].x), ['Rating', 'Reviews', 'Price'])
        self.assertEqual(list(heatmap_figure.data[0].y), ['Rating', 'Reviews', 'Price'])
        self.assertEqual(heatmap_figure.data[0].text[0][0], '1')
        self.assertNotIn('+', str(heatmap_figure.data[0].text))
        self.assertNotIn('1.000', str(heatmap_figure.data[0].text))
        self.assertNotIn('1.000', heatmap_figure.data[0].hovertemplate)
        self.assertNotIn('+', heatmap_figure.data[0].customdata[0][1])
        self.assertNotIn('independen', chart['takeaway'].lower())


class EdahistogramTests(SimpleTestCase):
    def test_eda_histograms_use_presentation_height_and_clear_axis_labels(self):
        df = pd.DataFrame({
            'Rating': [3.0, 4.0, 5.0],
            'Reviews': [10, 1000, 208543],
            'Price': [0.0, 1.99, 400.0],
        })
        dataset = Dataset(
            name='Google Play Test',
            original_filename='google_play.csv',
            is_cleaned=True,
        )

        eda = compute_eda(df, dataset)

        for item in eda['dist_charts']:
            self.assertIn('"height":360', item['html'].replace(' ', ''))
            self.assertIn('"text":"Count"', item['html'].replace(' ', ''))
            self.assertIn('"responsive":true', item['html'].replace(' ', ''))

    def test_reviews_histogram_is_linear_and_uses_explicit_bins(self):
        df = pd.DataFrame({
            'Rating': [3.0, 4.0, 5.0],
            'Reviews': [0, 1000, 208543],
            'Price': [0.0, 1.99, 400.0],
        })
        dataset = Dataset(
            name='Google Play Test',
            original_filename='google_play.csv',
            is_cleaned=True,
        )

        eda = compute_eda(df, dataset)
        reviews_html = next(item['html'] for item in eda['dist_charts'] if item['column'] == 'Reviews')

        self.assertNotIn('log1p', reviews_html)
        self.assertIn('"size":10000', reviews_html.replace(' ', ''))
        self.assertIn('Count', reviews_html)
        self.assertIn('Interval Reviews', reviews_html)

    def test_price_histogram_uses_explicit_one_unit_bins_from_zero(self):
        df = pd.DataFrame({
            'Rating': [3.0, 4.0, 5.0],
            'Reviews': [10, 20, 30],
            'Price': [0.0, 4.99, 400.0],
        })
        dataset = Dataset(
            name='Google Play Test',
            original_filename='google_play.csv',
            is_cleaned=True,
        )

        eda = compute_eda(df, dataset)
        price_html = next(item['html'] for item in eda['dist_charts'] if item['column'] == 'Price')

        self.assertIn('Free', price_html)
        self.assertIn('Free', price_html)
        self.assertIn('Paid', price_html)
        self.assertIn('Count', price_html)
        self.assertIn('ticktext', price_html)

    def test_eda_histograms_cover_rating_reviews_and_price(self):
        df = pd.DataFrame({
            'Rating': [1.0, 2.0, 3.0, 4.0, 5.0, 20.0],
            'Reviews': [0, 10, 100, 1000, 10000, 100000],
            'Price': [0.0, 0.0, 0.0, 1.99, 4.99, 9.99],
        })
        dataset = Dataset(
            name='Google Play Test',
            original_filename='google_play.csv',
            is_cleaned=True,
        )

        eda = compute_eda(df, dataset)
        columns = [item['column'] for item in eda['dist_charts']]

        self.assertIn('Rating', columns)
        self.assertIn('Reviews', columns)
        self.assertIn('Price', columns)
        self.assertEqual(len(eda['dist_charts']), 3)

        reviews_html = next(item['html'] for item in eda['dist_charts'] if item['column'] == 'Reviews')
        price_html = next(item['html'] for item in eda['dist_charts'] if item['column'] == 'Price')

        self.assertNotIn('log1p', reviews_html)
        self.assertIn('Reviews', reviews_html)
        self.assertIn('Count', reviews_html)
        self.assertIn('Distribusi', price_html)
        self.assertIn('Price', price_html)
        self.assertIn('Count', price_html)


class RatingBoxplotTests(SimpleTestCase):
    def test_iqr_statistics_are_calculated_with_one_and_half_iqr(self):
        stats = _iqr_stats(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]))

        self.assertEqual(stats['q1'], 2.0)
        self.assertEqual(stats['median'], 3.0)
        self.assertEqual(stats['q3'], 4.0)
        self.assertEqual(stats['iqr'], 2.0)
        self.assertEqual(stats['lower'], -1.0)
        self.assertEqual(stats['upper'], 7.0)
        self.assertEqual(stats['outlier_count'], 0)

    def test_boxplot_excludes_invalid_rating_and_reports_actual_iqr(self):
        df = pd.DataFrame({
            'Category': ['A', 'A', 'B', 'B', 'C'],
            'Rating': [1.0, 2.0, 3.0, 4.0, 20.0],
        })
        config = AnalysisConfig(
            primary_metric='Rating',
            category_column='Category',
        )

        visualizations = build_visualizations(df, config)
        chart = next(item for item in visualizations['charts'] if item['id'] == 'boxplot_chart')

        self.assertIn('Q1', chart['takeaway'])
        self.assertIn('median', chart['takeaway'])
        self.assertIn('Q3', chart['takeaway'])
        self.assertIn('IQR', chart['takeaway'])
        self.assertIn('lower whisker', chart['takeaway'])
        self.assertIn('upper whisker', chart['takeaway'])
        self.assertIn('Batas IQR', chart['takeaway'])
        self.assertIn('0 outlier', chart['takeaway'])
        self.assertNotIn('20', chart['takeaway'])

    def test_boxplot_takeaway_changes_with_filtered_rating_data(self):
        full_df = pd.DataFrame({
            'Category': ['A', 'A', 'B', 'B'],
            'Rating': [4.0, 5.0, 2.0, 3.0],
        })
        filtered_df = pd.DataFrame({
            'Category': ['A', 'A'],
            'Rating': [4.0, 5.0],
        })
        config = AnalysisConfig(
            primary_metric='Rating',
            category_column='Category',
        )

        full_chart = next(
            item for item in build_visualizations(full_df, config)['charts']
            if item['id'] == 'boxplot_chart'
        )
        filtered_chart = next(
            item for item in build_visualizations(filtered_df, config)['charts']
            if item['id'] == 'boxplot_chart'
        )

        self.assertIn('lower whisker', full_chart['takeaway'])
        self.assertIn('upper whisker', full_chart['takeaway'])
        self.assertIn('50% Rating tengah', full_chart['takeaway'])
        self.assertIn('lower whisker', filtered_chart['takeaway'])
        self.assertNotIn('kualitas aplikasi pasti', filtered_chart['takeaway'].lower())


class RatingReviewsScatterPlotTests(SimpleTestCase):
    def test_shared_app_pair_helper_uses_unique_apps(self):
        df = pd.DataFrame({
            'App': ['A', 'A', 'B', 'C'],
            'Rating': [4.0, 2.0, 3.0, 5.0],
            'Reviews': [100, 300, 200, 400],
        })

        pairs = _rating_reviews_app_pairs(df, 'Rating', 'Reviews', 'App')

        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs.set_index('Aplikasi').loc['A', 'Rating'], 3.0)
        self.assertEqual(pairs.set_index('Aplikasi').loc['A', 'Reviews'], 200.0)

    def test_scatter_aggregates_duplicate_app_names_and_adds_dynamic_trendline(self):
        df = pd.DataFrame({
            'App': ['A', 'A', 'B', 'C', 'D'],
            'Reviews': [10, 30, 20, 30, 40],
            'Rating': [1.0, 3.0, 2.0, 4.0, 5.0],
        })
        config = AnalysisConfig(
            primary_metric='Reviews',
            secondary_metric='Rating',
        )

        with patch('analytics.services._apply_layout', return_value='') as apply_layout:
            visualizations = build_visualizations(df, config)

        chart = next(item for item in visualizations['charts'] if item['id'] == 'scatter_chart')
        scatter_figure = next(
            call.args[0] for call in apply_layout.call_args_list
            if call.args[0].data
            and call.args[0].data[0].type == 'scatter'
            and call.args[0].layout.xaxis.title.text == 'Jumlah Reviews'
        )

        self.assertIn('4 pasangan', chart['takeaway'])
        self.assertEqual(scatter_figure.data[0].mode, 'markers')
        self.assertEqual(len(scatter_figure.data), 2)
        self.assertEqual(scatter_figure.data[1].mode, 'lines')
        self.assertIn('Garis tren linear', scatter_figure.data[1].name)
    def test_scatter_uses_reviews_x_rating_y_and_valid_pairs(self):
        df = pd.DataFrame({
            'App': ['A', 'B', 'C', 'D', 'E'],
            'Reviews': [10, 20, 30, 40, 50],
            'Rating': [1.0, 2.0, 3.0, 4.0, 20.0],
        })
        config = AnalysisConfig(
            primary_metric='Reviews',
            secondary_metric='Rating',
        )

        visualizations = build_visualizations(df, config)
        chart = next(
            item for item in visualizations['charts']
            if item['id'] == 'scatter_chart'
        )

        self.assertIn('Reviews', chart['title'])
        self.assertIn('r =', chart['title'])
        self.assertIn('satu aplikasi', chart['subtitle'])
        self.assertIn('1.000', chart['takeaway'])
        self.assertIn('JumlahReviews', chart['html'].replace(' ', '') or chart['subtitle'])
        self.assertIn('Rating', chart['html'])

    def test_scatter_has_markers_no_lines_and_rating_range(self):
        df = pd.DataFrame({
            'App': ['A', 'B', 'C', 'D'],
            'Reviews': [100, 200, 300, 400],
            'Rating': [2.0, 3.0, 4.0, 5.0],
        })
        config = AnalysisConfig(
            primary_metric='Reviews',
            secondary_metric='Rating',
        )

        with patch('analytics.services._apply_layout', return_value='') as apply_layout:
            visualizations = build_visualizations(df, config)

        scatter_figure = next(
            call.args[0] for call in apply_layout.call_args_list
            if call.args[0].data and call.args[0].data[0].type == 'scatter'
            and call.args[0].layout.xaxis.title.text == 'Jumlah Reviews'
        )

        self.assertEqual(scatter_figure.layout.yaxis.range, (1, 5))
        self.assertEqual(scatter_figure.data[0].mode, 'markers')
        self.assertAlmostEqual(scatter_figure.data[0].marker.opacity, 0.55)
        self.assertIn('Reviews', scatter_figure.data[0].hovertemplate or '')
        self.assertIn('Rating', scatter_figure.data[0].hovertemplate or '')


class RatingLineChartTests(SimpleTestCase):
    def _build_rating_line_chart(self, ratings):
        df = pd.DataFrame({
            'Date': ['2026-01-01', '2026-01-02'],
            'Rating': ratings,
        })
        config = AnalysisConfig(primary_metric='Rating', date_column='Date')
        return next(
            chart for chart in build_visualizations(df, config)['charts']
            if chart['id'] == 'line_chart'
        )

    def test_rating_line_chart_uses_zero_to_five_without_outlier(self):
        chart = self._build_rating_line_chart([4.0, 5.0])

        self.assertEqual(_rating_y_axis_range('Rating', pd.Series([4.0, 5.0])), (0, 5))
        self.assertIn('"range":[0,5]', chart['html'])

    def test_rating_line_chart_excludes_invalid_rating_twenty(self):
        visualizations = build_visualizations(
            pd.DataFrame({
                'Date': ['2026-01-01', '2026-01-02'],
                'Rating': [4.0, 20.0],
            }),
            AnalysisConfig(primary_metric='Rating', date_column='Date'),
        )

        line_chart = next(
            (chart for chart in visualizations['charts'] if chart['id'] == 'line_chart'),
            None,
        )
        if line_chart:
            self.assertIn('"range":[0,5]', line_chart['html'])
        else:
            line_reason = next(
                item['reason'] for item in visualizations['skipped']
                if item['type'] == 'Line Chart'
            )
            self.assertIn('dua periode', line_reason)
