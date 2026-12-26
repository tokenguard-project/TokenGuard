"""add_execution_token_tree_schema

Revision ID: bfdef5a8a52b
Revises: f00d33b65102
Create Date: 2026-05-15 20:01:35.429129

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'bfdef5a8a52b'
down_revision: Union[str, Sequence[str], None] = 'f00d33b65102'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── Create new Execution Token Tree tables ──

    op.create_table('agent_runs',
        sa.Column('id', sa.String(), nullable=False),
        sa.Column('session_id', sa.String(), nullable=False),
        sa.Column('turn_id', sa.String(), nullable=False),
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('ended_at', sa.DateTime(), nullable=True),
        sa.Column('status', sa.String(), nullable=True),
        sa.Column('api_call_count', sa.Integer(), nullable=True),
        sa.Column('action_count', sa.Integer(), nullable=True),
        sa.Column('intermediate_response_count', sa.Integer(), nullable=True),
        sa.Column('final_response_id', sa.String(), nullable=True),
        sa.Column('total_tokens', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['session_id'], ['sessions.id']),
        sa.ForeignKeyConstraint(['turn_id'], ['turns.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_agent_runs_session_id', 'agent_runs', ['session_id'])
    op.create_index('ix_agent_runs_turn_id', 'agent_runs', ['turn_id'])

    op.create_table('segments',
        sa.Column('id', sa.String(), nullable=False),
        sa.Column('session_id', sa.String(), nullable=False),
        sa.Column('turn_id', sa.String(), nullable=False),
        sa.Column('run_id', sa.String(), nullable=False),
        sa.Column('parent_segment_id', sa.String(), nullable=True),
        sa.Column('index', sa.Integer(), nullable=True),
        sa.Column('segment_type', sa.String(), nullable=False),
        sa.Column('title', sa.String(), nullable=False),
        sa.Column('summary', sa.String(), nullable=True),
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('ended_at', sa.DateTime(), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=True),
        sa.Column('boundary_source', sa.String(), nullable=True),
        sa.Column('total_input_tokens', sa.Integer(), nullable=True),
        sa.Column('total_output_tokens', sa.Integer(), nullable=True),
        sa.Column('total_cache_read_tokens', sa.Integer(), nullable=True),
        sa.Column('total_cache_write_tokens', sa.Integer(), nullable=True),
        sa.Column('total_tokens', sa.Integer(), nullable=True),
        sa.Column('estimated_waste_tokens', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['parent_segment_id'], ['segments.id']),
        sa.ForeignKeyConstraint(['run_id'], ['agent_runs.id']),
        sa.ForeignKeyConstraint(['session_id'], ['sessions.id']),
        sa.ForeignKeyConstraint(['turn_id'], ['turns.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_segments_session_id', 'segments', ['session_id'])
    op.create_index('ix_segments_turn_id', 'segments', ['turn_id'])
    op.create_index('ix_segments_run_id', 'segments', ['run_id'])

    op.create_table('api_calls',
        sa.Column('id', sa.String(), nullable=False),
        sa.Column('session_id', sa.String(), nullable=False),
        sa.Column('turn_id', sa.String(), nullable=False),
        sa.Column('run_id', sa.String(), nullable=False),
        sa.Column('segment_id', sa.String(), nullable=True),
        sa.Column('message_id', sa.String(), nullable=True),
        sa.Column('parent_message_id', sa.String(), nullable=True),
        sa.Column('provider', sa.String(), nullable=True),
        sa.Column('model', sa.String(), nullable=True),
        sa.Column('stop_reason', sa.String(), nullable=True),
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('input_tokens', sa.Integer(), nullable=True),
        sa.Column('output_tokens', sa.Integer(), nullable=True),
        sa.Column('cache_read_tokens', sa.Integer(), nullable=True),
        sa.Column('cache_write_tokens', sa.Integer(), nullable=True),
        sa.Column('total_tokens', sa.Integer(), nullable=True),
        sa.Column('thinking_summary', sa.String(), nullable=True),
        sa.Column('text_summary', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['run_id'], ['agent_runs.id']),
        sa.ForeignKeyConstraint(['segment_id'], ['segments.id']),
        sa.ForeignKeyConstraint(['session_id'], ['sessions.id']),
        sa.ForeignKeyConstraint(['turn_id'], ['turns.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_api_calls_session_id', 'api_calls', ['session_id'])
    op.create_index('ix_api_calls_turn_id', 'api_calls', ['turn_id'])
    op.create_index('ix_api_calls_run_id', 'api_calls', ['run_id'])
    op.create_index('ix_api_calls_segment_id', 'api_calls', ['segment_id'])

    op.create_table('responses',
        sa.Column('id', sa.String(), nullable=False),
        sa.Column('session_id', sa.String(), nullable=False),
        sa.Column('turn_id', sa.String(), nullable=False),
        sa.Column('run_id', sa.String(), nullable=False),
        sa.Column('segment_id', sa.String(), nullable=True),
        sa.Column('api_call_id', sa.String(), nullable=False),
        sa.Column('response_type', sa.String(), nullable=False),
        sa.Column('content_summary', sa.Text(), nullable=True),
        sa.Column('output_tokens', sa.Integer(), nullable=True),
        sa.Column('is_user_visible', sa.Boolean(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['api_call_id'], ['api_calls.id']),
        sa.ForeignKeyConstraint(['run_id'], ['agent_runs.id']),
        sa.ForeignKeyConstraint(['segment_id'], ['segments.id']),
        sa.ForeignKeyConstraint(['session_id'], ['sessions.id']),
        sa.ForeignKeyConstraint(['turn_id'], ['turns.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_responses_session_id', 'responses', ['session_id'])
    op.create_index('ix_responses_turn_id', 'responses', ['turn_id'])
    op.create_index('ix_responses_run_id', 'responses', ['run_id'])
    op.create_index('ix_responses_segment_id', 'responses', ['segment_id'])
    op.create_index('ix_responses_api_call_id', 'responses', ['api_call_id'])

    # ── Modify sessions: rename cached tokens fields ──

    with op.batch_alter_table('sessions') as batch_op:
        batch_op.alter_column('total_cached_input_tokens', new_column_name='total_cache_read_tokens')
        batch_op.alter_column('total_cached_output_tokens', new_column_name='total_cache_write_tokens')

    # ── Modify turns: add new fields, drop role ──

    with op.batch_alter_table('turns') as batch_op:
        batch_op.add_column(sa.Column('user_message_id', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('prompt_summary', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('status', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('total_input_tokens', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('total_output_tokens', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('total_cache_read_tokens', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('total_cache_write_tokens', sa.Integer(), nullable=True))
        batch_op.drop_column('role')

    # ── Modify agent_actions: add new fields, rename cache columns ──

    with op.batch_alter_table('agent_actions') as batch_op:
        batch_op.add_column(sa.Column('run_id', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('segment_id', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('api_call_id', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('tool_call_id', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('result_message_id', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('arguments_json', sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column('result_summary', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('error_message', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('estimated_result_tokens', sa.Integer(), nullable=True))
        batch_op.alter_column('cached_input_tokens', new_column_name='cache_read_tokens')
        batch_op.alter_column('cached_output_tokens', new_column_name='cache_write_tokens')
        batch_op.create_foreign_key('fk_agent_actions_run_id', 'agent_runs', ['run_id'], ['id'])
        batch_op.create_foreign_key('fk_agent_actions_segment_id', 'segments', ['segment_id'], ['id'])
        batch_op.create_foreign_key('fk_agent_actions_api_call_id', 'api_calls', ['api_call_id'], ['id'])

    op.create_index('ix_agent_actions_run_id', 'agent_actions', ['run_id'])
    op.create_index('ix_agent_actions_segment_id', 'agent_actions', ['segment_id'])
    op.create_index('ix_agent_actions_api_call_id', 'agent_actions', ['api_call_id'])


def downgrade() -> None:
    # ── Revert agent_actions ──

    with op.batch_alter_table('agent_actions') as batch_op:
        batch_op.drop_index('ix_agent_actions_api_call_id')
        batch_op.drop_index('ix_agent_actions_segment_id')
        batch_op.drop_index('ix_agent_actions_run_id')
        batch_op.drop_constraint('fk_agent_actions_api_call_id', type_='foreignkey')
        batch_op.drop_constraint('fk_agent_actions_segment_id', type_='foreignkey')
        batch_op.drop_constraint('fk_agent_actions_run_id', type_='foreignkey')
        batch_op.alter_column('cache_read_tokens', new_column_name='cached_input_tokens')
        batch_op.alter_column('cache_write_tokens', new_column_name='cached_output_tokens')
        batch_op.drop_column('estimated_result_tokens')
        batch_op.drop_column('error_message')
        batch_op.drop_column('result_summary')
        batch_op.drop_column('arguments_json')
        batch_op.drop_column('result_message_id')
        batch_op.drop_column('tool_call_id')
        batch_op.drop_column('api_call_id')
        batch_op.drop_column('segment_id')
        batch_op.drop_column('run_id')

    # ── Revert turns ──

    with op.batch_alter_table('turns') as batch_op:
        batch_op.add_column(sa.Column('role', sa.String(), nullable=True))
        batch_op.drop_column('total_cache_write_tokens')
        batch_op.drop_column('total_cache_read_tokens')
        batch_op.drop_column('total_output_tokens')
        batch_op.drop_column('total_input_tokens')
        batch_op.drop_column('status')
        batch_op.drop_column('prompt_summary')
        batch_op.drop_column('user_message_id')

    # ── Revert sessions ──

    with op.batch_alter_table('sessions') as batch_op:
        batch_op.alter_column('total_cache_read_tokens', new_column_name='total_cached_input_tokens')
        batch_op.alter_column('total_cache_write_tokens', new_column_name='total_cached_output_tokens')

    # ── Drop new tables ──

    op.drop_index('ix_responses_api_call_id', table_name='responses')
    op.drop_index('ix_responses_segment_id', table_name='responses')
    op.drop_index('ix_responses_run_id', table_name='responses')
    op.drop_index('ix_responses_turn_id', table_name='responses')
    op.drop_index('ix_responses_session_id', table_name='responses')
    op.drop_table('responses')

    op.drop_index('ix_api_calls_segment_id', table_name='api_calls')
    op.drop_index('ix_api_calls_run_id', table_name='api_calls')
    op.drop_index('ix_api_calls_turn_id', table_name='api_calls')
    op.drop_index('ix_api_calls_session_id', table_name='api_calls')
    op.drop_table('api_calls')

    op.drop_index('ix_segments_run_id', table_name='segments')
    op.drop_index('ix_segments_turn_id', table_name='segments')
    op.drop_index('ix_segments_session_id', table_name='segments')
    op.drop_table('segments')

    op.drop_index('ix_agent_runs_turn_id', table_name='agent_runs')
    op.drop_index('ix_agent_runs_session_id', table_name='agent_runs')
    op.drop_table('agent_runs')
