from django import forms
from .models import AnalysisConfig, Dataset


class DatasetUploadForm(forms.Form):
    name = forms.CharField(
        max_length=200,
        required=False,
        label='Nama Dataset',
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Contoh: Data Penjualan Q1 2026 (opsional, default dari nama file)',
        }),
    )
    description = forms.CharField(
        required=False,
        label='Deskripsi Dataset',
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 2,
            'placeholder': 'Catatan singkat konteks atau sumber dataset...',
        }),
    )
    csv_file = forms.FileField(
        label='File Dataset (.csv)',
        widget=forms.ClearableFileInput(attrs={
            'class': 'form-control',
            'accept': '.csv,text/csv',
        }),
    )
    activate_immediately = forms.BooleanField(
        required=False,
        initial=True,
        label='Jadikan sebagai dataset aktif di Dashboard',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'}),
    )


class DatasetReplaceForm(forms.Form):
    csv_file = forms.FileField(
        label='File CSV Pengganti (.csv)',
        widget=forms.ClearableFileInput(attrs={
            'class': 'form-control',
            'accept': '.csv,text/csv',
        }),
    )
    description = forms.CharField(
        required=False,
        label='Catatan Pembaruan',
        widget=forms.TextInput(attrs={
            'class': 'form-control',
            'placeholder': 'Alasan penggantian atau versi dataset terbaru...',
        }),
    )


class CleaningOptionsForm(forms.Form):
    DUPLICATE_CHOICES = [
        ('drop_first', 'Hapus duplikat identik (simpan baris pertama)'),
        ('keep_all', 'Pertahankan seluruh baris duplikat'),
    ]
    MISSING_NUM_CHOICES = [
        ('median', 'Imputasi dengan Median (tahan terhadap outlier)'),
        ('mean', 'Imputasi dengan Rata-rata (Mean)'),
        ('zero', 'Isi dengan nilai 0'),
        ('drop_rows', 'Hapus baris yang memiliki missing value'),
        ('keep', 'Biarkan kosong (tanpa imputasi)'),
    ]
    MISSING_CAT_CHOICES = [
        ('mode', 'Imputasi dengan Modus (nilai paling sering)'),
        ('unknown', 'Isi dengan "Tidak Diketahui"'),
        ('drop_rows', 'Hapus baris yang memiliki missing value'),
        ('keep', 'Biarkan kosong (tanpa imputasi)'),
    ]
    OUTLIER_CHOICES = [
        ('flag_only', 'Deteksi & laporkan saja tanpa menghapus data (Disarankan)'),
        ('winsorize', 'Winsorize: batasi nilai ekstrem ke batas IQR [Q1-1.5*IQR, Q3+1.5*IQR]'),
        ('remove', 'Hapus baris outlier di luar batas IQR'),
        ('none', 'Abaikan deteksi outlier'),
    ]

    duplicate_strategy = forms.ChoiceField(
        choices=DUPLICATE_CHOICES,
        initial='drop_first',
        label='1. Penanganan Duplikat',
        widget=forms.Select(attrs={'class': 'form-select'}),
    )
    missing_numeric_strategy = forms.ChoiceField(
        choices=MISSING_NUM_CHOICES,
        initial='median',
        label='2. Missing Value (Kolom Numerik)',
        widget=forms.Select(attrs={'class': 'form-select'}),
    )
    missing_categorical_strategy = forms.ChoiceField(
        choices=MISSING_CAT_CHOICES,
        initial='mode',
        label='3. Missing Value (Kolom Kategorikal)',
        widget=forms.Select(attrs={'class': 'form-select'}),
    )
    outlier_strategy = forms.ChoiceField(
        choices=OUTLIER_CHOICES,
        initial='flag_only',
        label='4. Penanganan Outlier (Metode IQR)',
        widget=forms.Select(attrs={'class': 'form-select'}),
    )
    convert_types = forms.BooleanField(
        required=False,
        initial=True,
        label='5. Deteksi & Konversi Tipe Data Otomatis (Tanggal & Angka)',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'}),
    )
    trim_whitespace = forms.BooleanField(
        required=False,
        initial=True,
        label='6. Normalisasi Spasi & String Kosong ("NULL", "None", "")',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'}),
    )


class AnalysisConfigForm(forms.ModelForm):
    class Meta:
        model = AnalysisConfig
        fields = [
            'date_column',
            'primary_metric',
            'secondary_metric',
            'category_column',
            'region_column',
            'aggregation_method',
        ]
        labels = {
            'date_column': 'Kolom Tanggal / Periode',
            'primary_metric': 'Metrik Numerik Utama',
            'secondary_metric': 'Metrik Numerik Sekunder (untuk Korelasi/Scatter)',
            'category_column': 'Kolom Kategori Utama',
            'region_column': 'Kolom Wilayah / Lokasi',
            'aggregation_method': 'Metode Agregasi KPI',
        }

    def __init__(self, *args, column_choices=None, numeric_choices=None, categorical_choices=None, date_choices=None, **kwargs):
        super().__init__(*args, **kwargs)
        empty = [('', '-- Tidak Digunakan / Tidak Tersedia --')]
        all_cols = empty + [(c, c) for c in (column_choices or [])]
        num_cols = empty + [(c, c) for c in (numeric_choices or column_choices or [])]
        cat_cols = empty + [(c, c) for c in (categorical_choices or column_choices or [])]
        dt_cols = empty + [(c, c) for c in (date_choices or column_choices or [])]

        self.fields['date_column'].widget = forms.Select(choices=dt_cols, attrs={'class': 'form-select'})
        self.fields['primary_metric'].widget = forms.Select(choices=num_cols, attrs={'class': 'form-select'})
        self.fields['secondary_metric'].widget = forms.Select(choices=num_cols, attrs={'class': 'form-select'})
        self.fields['category_column'].widget = forms.Select(choices=cat_cols, attrs={'class': 'form-select'})
        self.fields['region_column'].widget = forms.Select(choices=cat_cols, attrs={'class': 'form-select'})
        self.fields['aggregation_method'].widget = forms.Select(
            choices=AnalysisConfig.AGGREGATION_CHOICES,
            attrs={'class': 'form-select'},
        )
        self.all_columns = column_choices or []
