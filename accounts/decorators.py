from functools import wraps
from django.conf import settings
from django.http import HttpResponseForbidden
from django.shortcuts import redirect
from urllib.parse import quote


def is_admin_user(user) -> bool:
    """Return True only if user is an authenticated staff/superuser Admin."""
    return bool(user and user.is_authenticated and (user.is_staff or user.is_superuser))


def admin_required(view_func):
    """Protect admin views: redirect anonymous users to login, forbid non-admin users."""

    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated:
            next_url = quote(request.get_full_path(), safe='/:?=&')
            return redirect(f"{settings.LOGIN_URL}?next={next_url}")
        if not is_admin_user(request.user):
            return HttpResponseForbidden(
                "Akses ditolak. Halaman ini hanya dapat diakses oleh Administrator."
            )
        return view_func(request, *args, **kwargs)

    return _wrapped
