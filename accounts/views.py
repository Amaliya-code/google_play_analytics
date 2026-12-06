from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth.forms import AuthenticationForm
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from .decorators import is_admin_user


def admin_login_view(request):
    """Handle Admin authentication using Django's built-in User and AuthenticationForm."""
    if is_admin_user(request.user):
        return redirect('dashboard:admin_dashboard')

    next_url = request.GET.get('next') or request.POST.get('next') or ''

    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            if not is_admin_user(user):
                messages.error(
                    request,
                    'Akun ini tidak memiliki hak akses Administrator.',
                )
            else:
                login(request, user)
                messages.success(request, f'Selamat datang, {user.username}.')
                if next_url and next_url.startswith('/'):
                    return redirect(next_url)
                return redirect('dashboard:admin_dashboard')
        else:
            messages.error(request, 'Username atau password tidak valid.')
    else:
        form = AuthenticationForm(request)

    return render(
        request,
        'accounts/login.html',
        {
            'form': form,
            'next': next_url,
            'page_title': 'Login Administrator',
        },
    )


@require_POST
def admin_logout_view(request):
    """Log out the current Admin and return to Viewer dashboard."""
    logout(request)
    messages.info(request, 'Anda telah keluar dari mode Administrator.')
    return redirect('dashboard:overview')
