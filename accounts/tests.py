from django.test import TestCase
from django.urls import reverse
from django.contrib.auth.models import User
from .models import UserProfile


class RegistrationTests(TestCase):
    def test_register_creates_single_profile(self):
        """Registration should create a User and exactly one UserProfile with the chosen role."""
        data = {
            'username': 'newuser',
            'email': 'newuser@example.com',
            'password': 'securepass123',
            'confirm_password': 'securepass123',
            'role': 'admin',
        }
        response = self.client.post(reverse('accounts:register'), data)
        self.assertRedirects(response, reverse('accounts:login'))

        user = User.objects.get(username='newuser')
        # signal should have created profile
        profile = UserProfile.objects.filter(user=user)
        self.assertEqual(profile.count(), 1)
        self.assertEqual(profile.first().role, 'admin')

    def test_register_password_mismatch(self):
        data = {
            'username': 'foo',
            'email': 'foo@example.com',
            'password': 'a',
            'confirm_password': 'b',
        }
        response = self.client.post(reverse('accounts:register'), data)
        self.assertRedirects(response, reverse('accounts:register'))
        self.assertFalse(User.objects.filter(username='foo').exists())
