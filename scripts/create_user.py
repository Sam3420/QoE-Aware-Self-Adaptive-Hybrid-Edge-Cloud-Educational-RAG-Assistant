"""Create and manage web-app logins (admin / student) in the app database (DATABASE_URL, default data/app.db).

Usage:
  .venv\\Scripts\\python scripts\\create_user.py admin  <username>                      # prompts for the password
  .venv\\Scripts\\python scripts\\create_user.py student <username> --name "P01"        # also creates the learner
  .venv\\Scripts\\python scripts\\create_user.py student <username> --learner <learner-id>  # an existing learner
  .venv\\Scripts\\python scripts\\create_user.py students P01 P02 P03 ... --passwords-out data/study_logins.csv
  .venv\\Scripts\\python scripts\\create_user.py password <username>                   # set a new password
  .venv\\Scripts\\python scripts\\create_user.py disable  <username>  |  enable <username>
  .venv\\Scripts\\python scripts\\create_user.py list

`students` creates one student per name with a random password and writes username,password to the CSV given
(keep it out of git: data/ is ignored). Nothing is printed or stored in plain text otherwise.
"""
import argparse
import csv
import getpass
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.init_db import create_tables  # noqa: E402
from app.db.models.learner import LearnerProfile  # noqa: E402
from app.db.models.user_account import UserAccount  # noqa: E402
from app.db.session import SessionLocal, engine  # noqa: E402
from webapi.auth import create_account, set_password  # noqa: E402


def _password(given: str | None) -> str:
    if given:
        return given
    first = getpass.getpass("Password (at least 8 characters): ")
    if first != getpass.getpass("Repeat the password: "):
        raise ValueError("The passwords differ.")
    return first


def _student(db, username: str, password: str, name: str | None, learner_id: str | None) -> UserAccount:
    if learner_id is None:
        learner = LearnerProfile(display_name=name or username)
        db.add(learner)
        db.flush()
        learner_id = learner.id
    elif db.get(LearnerProfile, learner_id) is None:
        raise ValueError(f"No learner {learner_id}.")
    return create_account(db, username=username, password=password, role="student", learner_id=learner_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    admin = sub.add_parser("admin", help="create an admin")
    admin.add_argument("username")
    admin.add_argument("--password", help="omit to be prompted (keeps it out of the shell history)")
    student = sub.add_parser("student", help="create one student login")
    student.add_argument("username")
    student.add_argument("--password")
    student.add_argument("--name", help="display name of the new learner (default: the username)")
    student.add_argument("--learner", help="link to this existing learner id instead of creating one")
    many = sub.add_parser("students", help="create several students with random passwords")
    many.add_argument("usernames", nargs="+")
    many.add_argument("--passwords-out", required=True, type=Path)
    for name in ("password", "disable", "enable"):
        sub.add_parser(name).add_argument("username")
    sub.add_parser("list")
    args = parser.parse_args()

    print(f"Database: {get_settings().resolved_database_url}")
    create_tables(engine)  # adds the user_accounts table to an older database; changes nothing else
    with SessionLocal() as db:
        try:
            if args.command == "admin":
                create_account(db, username=args.username, password=_password(args.password), role="admin")
            elif args.command == "student":
                account = _student(db, args.username, _password(args.password), args.name, args.learner)
                print(f"learner id: {account.learner_id}")
            elif args.command == "students":
                if args.passwords_out.exists():
                    raise ValueError(f"{args.passwords_out} exists; choose another file.")
                rows = []
                for username in args.usernames:
                    password = secrets.token_urlsafe(9)  # 12 characters
                    _student(db, username, password, username, None)
                    rows.append((username.lower(), password))
                args.passwords_out.parent.mkdir(parents=True, exist_ok=True)
                with args.passwords_out.open("w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows([("username", "password"), *rows])
                print(f"{len(rows)} students created; logins written to {args.passwords_out}")
            elif args.command == "password":
                set_password(db, args.username, _password(None))
            elif args.command in ("disable", "enable"):
                account = db.scalar(select(UserAccount).where(UserAccount.username == args.username.lower()))
                if account is None:
                    raise ValueError(f"No account '{args.username}'.")
                account.active = args.command == "enable"
            elif args.command == "list":
                for a in db.scalars(select(UserAccount).order_by(UserAccount.role, UserAccount.username)):
                    print(f"{a.username:24} {a.role:8} {'active' if a.active else 'disabled':9} {a.learner_id or ''}")
                return 0
            db.commit()
        except ValueError as exc:
            db.rollback()
            print(f"error: {exc}", file=sys.stderr)
            return 1
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
