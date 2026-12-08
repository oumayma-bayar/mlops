
// ==========================================
// Jenkinsfile : Pipeline CI/CD du projet Churn
// ==========================================

pipeline {

    // Exécuter le pipeline sur un agent Jenkins disponible
    agent any

    // Options générales du pipeline
    options {
        timestamps()              // Horodater chaque ligne du journal
        disableConcurrentBuilds() // Éviter deux builds simultanés
    }

    // ==========================================
    // Étapes du pipeline
    // ==========================================
    stages {

        // --------------------------------------
        // 1. Installer les dépendances
        // --------------------------------------
        stage('Installer') {
            steps {
                // Créer un environnement virtuel Python
                sh 'python3 -m venv venv'

                // Installer les bibliothèques nécessaires
                sh 'venv/bin/pip install -r requirements.txt -r requirements-dev.txt'
            }
        }

        // --------------------------------------
        // 2. Entraîner le modèle
        // --------------------------------------
        stage('Entrainer') {
            steps {
                sh 'venv/bin/python entrainer_ci.py'
            }
        }

        // --------------------------------------
        // 3. Exécuter les tests
        // --------------------------------------
        stage('Tests') {
            steps {
                // Exécuter Pytest et générer un rapport JUnit
                sh 'venv/bin/pytest test_ci.py -v --junitxml=rapport.xml'
            }

            post {
                // Publier le rapport même si les tests échouent
                always {
                    junit 'rapport.xml'
                }
            }
        }

        // --------------------------------------
        // 4. Construire l'image Docker
        // --------------------------------------
        stage('Image Docker') {
            steps {
                // BUILD_NUMBER : numéro du build Jenkins
                sh 'docker build -t churn-api:$BUILD_NUMBER .'
            }
        }

        // --------------------------------------
        // 5. Publier l'image sur GHCR
        // Uniquement sur la branche develop
        // --------------------------------------
        stage('Publier sur GHCR') {

            when {
                branch 'develop'
            }

            steps {
                // Récupérer les identifiants depuis Jenkins Credentials
                withCredentials([
                    usernamePassword(
                        credentialsId: 'github-pat',
                        usernameVariable: 'GH_USER',
                        passwordVariable: 'GH_TOKEN'
                    )
                ]) {

                    sh '''
                        # Connexion à GitHub Container Registry
                        echo "$GH_TOKEN" | docker login ghcr.io \
                            -u "$GH_USER" --password-stdin

                        # Construire le nom de l'image
                        OWNER=$(echo "$GH_USER" | tr 'A-Z' 'a-z')
                        IMAGE="ghcr.io/$OWNER/churn-api:jenkins-$BUILD_NUMBER"

                        # Taguer et publier l'image
                        docker tag churn-api:$BUILD_NUMBER "$IMAGE"
                        docker push "$IMAGE"
                    '''
                }
            }

            post {
                // Fermer la session Docker après publication
                always {
                    sh 'docker logout ghcr.io'
                }
            }
        }
    }

    // ==========================================
    // Résultat final du pipeline
    // ==========================================
    post {

        success {
            echo "Pipeline terminé avec succès"
        }

        failure {
            echo "Pipeline en échec : ouvrez le journal de l'étape en rouge"
        }
    }
}
