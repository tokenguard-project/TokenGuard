"""add_causal_chain_knowledge_base

Revision ID: 6146dbaa715a
Revises: d1e2f3a4b5c6
Create Date: 2026-06-23 21:51:25.673037

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '6146dbaa715a'
down_revision: Union[str, Sequence[str], None] = 'd1e2f3a4b5c6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add causal_chain_patterns and causal_chain_outcomes tables."""
    op.create_table('causal_chain_patterns',
        sa.Column('id', sa.String(), nullable=False),
        sa.Column('chain_signature', sa.String(), nullable=False),
        sa.Column('pattern_class', sa.String(), nullable=False),
        sa.Column('verdict', sa.String(), nullable=False),
        sa.Column('verdict_confidence', sa.Float(), nullable=False),
        sa.Column('resource_profile', sa.JSON(), nullable=True),
        sa.Column('nodes_to_clear', sa.JSON(), nullable=True),
        sa.Column('prompt_hint', sa.Text(), nullable=True),
        sa.Column('hook_rule', sa.Text(), nullable=True),
        sa.Column('l1_l5_config', sa.Text(), nullable=True),
        sa.Column('root_prompt_summary', sa.String(), nullable=True),
        sa.Column('chain_summary', sa.String(), nullable=True),
        sa.Column('occurrence_count', sa.Integer(), nullable=True),
        sa.Column('first_seen_session_id', sa.String(), nullable=True),
        sa.Column('last_seen_session_id', sa.String(), nullable=True),
        sa.Column('observed_sessions', sa.JSON(), nullable=True),
        sa.Column('false_positive_count', sa.Integer(), nullable=True),
        sa.Column('enabled', sa.Boolean(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(
        'ix_causal_chain_patterns_chain_signature',
        'causal_chain_patterns', ['chain_signature'], unique=False
    )
    op.create_index(
        'ix_causal_chain_patterns_first_seen_session_id',
        'causal_chain_patterns', ['first_seen_session_id'], unique=False
    )
    op.create_index(
        'ix_causal_chain_patterns_pattern_class',
        'causal_chain_patterns', ['pattern_class'], unique=False
    )

    op.create_table('causal_chain_outcomes',
        sa.Column('id', sa.String(), nullable=False),
        sa.Column('pattern_id', sa.String(), nullable=False),
        sa.Column('session_id', sa.String(), nullable=False),
        sa.Column('span_id', sa.String(), nullable=True),
        sa.Column('outcome', sa.String(), nullable=False),
        sa.Column('is_false_positive', sa.Boolean(), nullable=True),
        sa.Column('notes', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['pattern_id'], ['causal_chain_patterns.id']),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(
        'ix_causal_chain_outcomes_pattern_id',
        'causal_chain_outcomes', ['pattern_id'], unique=False
    )
    op.create_index(
        'ix_causal_chain_outcomes_session_id',
        'causal_chain_outcomes', ['session_id'], unique=False
    )


def downgrade() -> None:
    """Remove causal_chain_patterns and causal_chain_outcomes tables."""
    op.drop_index('ix_causal_chain_outcomes_session_id', table_name='causal_chain_outcomes')
    op.drop_index('ix_causal_chain_outcomes_pattern_id', table_name='causal_chain_outcomes')
    op.drop_table('causal_chain_outcomes')
    op.drop_index('ix_causal_chain_patterns_pattern_class', table_name='causal_chain_patterns')
    op.drop_index('ix_causal_chain_patterns_first_seen_session_id', table_name='causal_chain_patterns')
    op.drop_index('ix_causal_chain_patterns_chain_signature', table_name='causal_chain_patterns')
    op.drop_table('causal_chain_patterns')
