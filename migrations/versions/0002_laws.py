"""Laws, their structure, article versions and links."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "laws",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("number", sa.Integer, nullable=False),
        sa.Column("year", sa.Integer, nullable=False),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("branches", sa.ARRAY(sa.Text), nullable=False),
        sa.Column("published_on", sa.Date, nullable=False),
        sa.Column("effective_on", sa.Date, nullable=False),
        sa.Column("source_name", sa.Text, nullable=False),
        sa.Column("source_url", sa.Text, nullable=False),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("kind", "number", "year"),
        sa.CheckConstraint("status IN ('draft', 'published')", name="laws_status"),
    )
    op.create_table(
        "law_nodes",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("law_id", sa.Integer, sa.ForeignKey("laws.id", ondelete="CASCADE"), nullable=False),
        sa.Column("parent_id", sa.Integer, sa.ForeignKey("law_nodes.id", ondelete="CASCADE"), index=True),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("scope", sa.Text, nullable=False),
        sa.Column("number", sa.Integer, nullable=False),
        sa.Column("suffix", sa.Text, nullable=False),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
    )
    op.create_index(
        "law_nodes_article",
        "law_nodes",
        ["law_id", "scope", "number", "suffix"],
        unique=True,
        postgresql_where=sa.text("kind = 'article'"),
    )
    op.create_table(
        "article_versions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "article_id", sa.Integer, sa.ForeignKey("law_nodes.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("valid_from", sa.Date, nullable=False),
        sa.Column("valid_to", sa.Date),
        sa.Column("source_page", sa.Integer, nullable=False),
        sa.CheckConstraint("valid_to > valid_from", name="article_versions_period"),
    )
    op.create_index(
        "article_versions_current",
        "article_versions",
        ["article_id"],
        unique=True,
        postgresql_where=sa.text("valid_to IS NULL"),
    )
    op.create_table(
        "relations",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column(
            "source_id",
            sa.Integer,
            sa.ForeignKey("law_nodes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("target_id", sa.Integer, sa.ForeignKey("law_nodes.id", ondelete="SET NULL"), index=True),
        sa.Column("target_law_number", sa.Integer, nullable=False),
        sa.Column("target_law_year", sa.Integer, nullable=False),
        sa.Column("target_scope", sa.Text),
        sa.Column("target_article", sa.Integer),
        sa.Column("target_detail", sa.Text, nullable=False),
        sa.Column("quote", sa.Text, nullable=False),
    )
    op.create_index("relations_target_law", "relations", ["target_law_number", "target_law_year"])


def downgrade() -> None:
    for table in ("relations", "article_versions", "law_nodes", "laws"):
        op.drop_table(table)
