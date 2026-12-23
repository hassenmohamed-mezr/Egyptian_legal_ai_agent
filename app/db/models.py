"""Database tables. Every change here needs a new file in migrations/versions."""

from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import ARRAY, CheckConstraint, ForeignKey, Index, Text, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map = {str: Text}


class Law(Base):
    """A law, or another instrument such as a ministerial decree."""

    __tablename__ = "laws"
    __table_args__ = (
        UniqueConstraint("kind", "number", "year"),
        CheckConstraint("status IN ('draft', 'published')", name="laws_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str]
    number: Mapped[int]
    year: Mapped[int]
    title: Mapped[str]
    branches: Mapped[list[str]] = mapped_column(ARRAY(Text))
    published_on: Mapped[date]
    effective_on: Mapped[date]
    source_name: Mapped[str]
    source_url: Mapped[str]
    status: Mapped[str] = mapped_column(default="draft")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    nodes: Mapped[list["LawNode"]] = relationship(
        back_populates="law", cascade="all, delete-orphan", passive_deletes=True
    )


class LawNode(Base):
    """One place in the tree of a law: a book, part, chapter, section or article."""

    __tablename__ = "law_nodes"
    __table_args__ = (
        Index(
            "law_nodes_article",
            "law_id",
            "scope",
            "number",
            "suffix",
            unique=True,
            postgresql_where="kind = 'article'",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    law_id: Mapped[int] = mapped_column(ForeignKey("laws.id", ondelete="CASCADE"))
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("law_nodes.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str]  # book, part, chapter, section, article
    scope: Mapped[str]  # issuance = the promulgating law, main = the law attached to it
    number: Mapped[int]
    suffix: Mapped[str] = mapped_column(default="")  # "مكرر" and the like
    title: Mapped[str] = mapped_column(default="")
    position: Mapped[int]  # order of appearance in the law

    law: Mapped[Law] = relationship(back_populates="nodes")
    parent: Mapped["LawNode | None"] = relationship(remote_side=[id])
    versions: Mapped[list["ArticleVersion"]] = relationship(
        back_populates="article", cascade="all, delete-orphan", passive_deletes=True
    )


class ArticleVersion(Base):
    """The text of an article during a period. An amendment adds a version and never edits an old one."""

    __tablename__ = "article_versions"
    __table_args__ = (
        Index("article_versions_current", "article_id", unique=True, postgresql_where="valid_to IS NULL"),
        CheckConstraint("valid_to > valid_from", name="article_versions_period"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("law_nodes.id", ondelete="CASCADE"))
    text: Mapped[str]  # as printed, one paragraph or list item per line
    valid_from: Mapped[date]
    valid_to: Mapped[date | None]  # first day the text no longer applies
    source_page: Mapped[int]

    article: Mapped[LawNode] = relationship(back_populates="versions")


class Relation(Base):
    """A link from an article to another article, or to a whole law.

    A link to a law that is not in the database yet keeps its number and year, with target_id empty.
    """

    __tablename__ = "relations"
    __table_args__ = (Index("relations_target_law", "target_law_number", "target_law_year"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("law_nodes.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str]  # refers_to, penalizes, repeals
    target_id: Mapped[int | None] = mapped_column(ForeignKey("law_nodes.id", ondelete="SET NULL"), index=True)
    target_law_number: Mapped[int]
    target_law_year: Mapped[int]
    target_scope: Mapped[str | None]
    target_article: Mapped[int | None]  # empty = the whole law
    target_detail: Mapped[str]  # for example "فقرة ثانية"
    quote: Mapped[str]


class Chunk(Base):
    """A searchable piece of one version of an article."""

    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("version_id", "position"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("article_versions.id", ondelete="CASCADE"))
    position: Mapped[int]
    context: Mapped[str]  # law, headings and article number
    text: Mapped[str]


class Embedding(Base):
    """The vector of a piece, per model, so a new model can be built beside the one in use.

    Search compares all vectors: exact, and fast enough for tens of thousands of pieces.
    """

    __tablename__ = "embeddings"

    chunk_id: Mapped[int] = mapped_column(ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True)
    model: Mapped[str] = mapped_column(primary_key=True)
    vector: Mapped[list[float]] = mapped_column(Vector())
