from accounts.decorators import is_admin_user
from datasets.models import Dataset


def active_dataset_context(request):
    """Provide active dataset status and Admin role flag globally to templates."""
    active_dataset = Dataset.objects.filter(is_active=True).select_related('metadata', 'analysis_config').first()
    return {
        'active_dataset': active_dataset,
        'has_active_dataset': active_dataset is not None,
        'is_admin': is_admin_user(request.user),
    }
