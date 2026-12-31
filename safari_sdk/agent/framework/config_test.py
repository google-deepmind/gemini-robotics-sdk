"""Tests for AgentFrameworkConfig.create."""

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized

from safari_sdk.agent.framework import config


class CreateTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if not flags.FLAGS.is_parsed():
      flags.FLAGS(['config_test'])

  @parameterized.parameters(
      ('stop_on_success', False),
      ('sd_thinking_budget', 0),
  )
  def test_explicit_falsy_argument_is_kept(self, name, value):
    created = config.AgentFrameworkConfig.create(**{name: value})

    self.assertEqual(getattr(created, name), value)

  def test_omitted_argument_uses_flag_default(self):
    created = config.AgentFrameworkConfig.create()

    self.assertTrue(created.stop_on_success)
    self.assertEqual(created.sd_thinking_budget, -1)


if __name__ == '__main__':
  absltest.main()
